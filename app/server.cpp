// NeuralScope 0.2 — C++17 telemetry broker. Single publisher, multiple independent viewers.
#include "third_party/httplib.h"
#include "third_party/json.hpp"
#include <condition_variable>
#include <deque>
#include <fstream>
#include <iostream>
#include <mutex>
#include <thread>
#include <cmath>
#include <chrono>
#include <sstream>
using json = nlohmann::json;
using namespace httplib;
using namespace std::chrono_literals;

static std::string read_file(const char* path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error(std::string("Missing file: ") + path);
    std::ostringstream s; s << in.rdbuf(); return s.str();
}
static void reply(Response &r, const json &j) { r.set_content(j.dump(), "application/json"); }
static bool auth(const Request &q, const std::string &key) {
    return !key.empty() && q.get_header_value("Authorization") == "Bearer " + key;
}
static json input(const Request &q) {
    if (q.get_header_value("Content-Type") != "application/json") throw std::invalid_argument("json");
    auto data = json::parse(q.body);
    if (!data.is_object()) throw std::invalid_argument("object");
    return data;
}

// Exact norms for complete snapshots, including biases. Summary-only publishers provide their own.
static void analyze(json &f) {
    if (!f.contains("w")) return;
    auto &W=f.at("w"), &G=f.at("g"), &D=f.at("d");
    if (W.size()!=G.size() || W.size()!=D.size()) throw std::invalid_argument("shape");
    double total=0, grad=0, delta=0, peak=0;
    json layers=json::array();
    for (size_t l=0;l<W.size();++l) {
        auto &w=W.at(l), &g=G.at(l), &d=D.at(l);
        if (!w.is_array() || w.size()!=g.size() || w.size()!=d.size()) throw std::invalid_argument("width");
        double a=0,b=0,c=0,m=0;
        for (size_t i=0;i<w.size();++i) {
            double x=w.at(i), y=g.at(i), z=d.at(i);
            a+=x*x; b+=y*y; c+=z*z; m=std::max(m,std::abs(y));
        }
        total+=a; grad+=b; delta+=c; peak=std::max(peak,m);
        layers.push_back({{"name","L"+std::to_string(l+1)},{"count",w.size()},
            {"w",sqrt(a)},{"g",sqrt(b)},{"d",sqrt(c)},{"peak",m}});
    }
    f["layers"]=std::move(layers);
    auto &s=f["metrics"];
    s["weight"]=sqrt(total); s["norm"]=sqrt(grad); s["update"]=sqrt(delta);
    s["ratio"]=sqrt(delta)/(sqrt(total)+1e-20); s["peak"]=peak;
}
struct Store {
    std::mutex mu;
    std::condition_variable cv;
    json meta, status, commands=json::array();
    std::deque<std::string> frames;
    size_t bytes=0;
    long long first=0, generation=0, revision=0;
    static constexpr size_t budget=24*1024*1024;
    void publish(const Request &q, Response &r) {
        json packet=input(q);
        std::string blob;
        if(packet.contains("frame")) {
            auto &f=packet.at("frame");
            if (!f.at("metrics").is_object() || !f.at("t").is_number_integer()) throw std::invalid_argument("frame");
            analyze(f);
            blob=f.dump();
            if (blob.size()>1024*1024) {r.status=413; return;}
        }
        std::lock_guard<std::mutex> lock(mu);
        bool changed=false;
        if (packet.contains("info")) {
            meta=packet["info"]; ++generation;
            first=bytes=0; frames.clear(); changed=true;
        }
        if(!blob.empty()){
            bytes+=blob.size();frames.push_back(std::move(blob));
            while(bytes>budget || frames.size()>2400){
                bytes-=frames.front().size();frames.pop_front();++first;
            }
            changed=true;
        }
        if (packet.contains("status") && status!=packet["status"]) {
            status=packet["status"]; changed=true;
        }
        if(changed){++revision;cv.notify_all();}
        reply(r,{{"actions",commands}});commands.clear();
    }
    void stream(const Request &q, Response &r){
        auto param=[&](const char* k){return q.has_param(k)?std::stoll(q.get_param_value(k)):-1LL;};
        auto g=param("gen"), next=param("next"), rev=param("rev");
        std::unique_lock<std::mutex> lock(mu);
        if (rev==revision && next>=first+(long long)frames.size())
            cv.wait_for(lock,900ms,[&]{return revision!=rev;});
        auto end=first+(long long)frames.size();
        bool reset=g!=generation || next<first || next>end;
        if(reset)next=first;
        json head={{"gen",generation},{"start",next},{"first",first},{"end",end},
                   {"rev",revision},{"bytes",bytes},{"status",status}};
        if(reset)head["info"]=meta;
        std::string body=head.dump();
        body.pop_back();body+=",\"frames\":[";
        for(auto i=next;i<end && i<next+64;++i){
            if(i!=next && body.size()>512*1024)break;
            if(i!=next)body+=',';
            body+=frames.at(size_t(i-first));
        }
        body+="]}";lock.unlock();
        r.set_content(std::move(body),"application/json");
    }
};

int main() try {
    std::string line;
    if(!std::getline(std::cin,line))return 1;
    auto cfg=json::parse(line);
    const std::string admin=cfg.at("admin"), writer=cfg.at("writer"), ip=cfg.value("ip","");
    if(admin.size()<32||writer.size()<32||admin==writer)return 2;
    const auto page=read_file("viewer.html"), qr=read_file("third_party/qrcode.js");
    Store store;
    Server local;
    auto base=[&](Server &sv, const std::string &token, bool owner){
        // Avoid SO_REUSEPORT: two independent runs must never share one listener.
        sv.set_socket_options([](socket_t socket) {
#ifdef _WIN32
            int value=1;
            setsockopt(socket,SOL_SOCKET,SO_EXCLUSIVEADDRUSE,reinterpret_cast<const char*>(&value),sizeof(value));
#else
            int value=1;
            setsockopt(socket,SOL_SOCKET,SO_REUSEADDR,&value,sizeof(value));
#endif
        });
        sv.new_task_queue=[](){return new ThreadPool(10);};
        sv.set_read_timeout(4,0);sv.set_write_timeout(5,0);
        sv.set_keep_alive_timeout(2);sv.set_payload_max_length(owner?2*1024*1024:1024);
        sv.set_default_headers({{"Cache-Control","no-store"},{"X-Content-Type-Options","nosniff"},
            {"Referrer-Policy","no-referrer"},{"X-Frame-Options","DENY"},
            {"Content-Security-Policy","default-src 'self'; connect-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'"}});
        sv.set_exception_handler([](const Request&,Response &r,std::exception_ptr){r.status=400;});
        sv.Get("/",[&](const Request&, Response &r){r.set_content(page,"text/html; charset=utf-8");});
        sv.Get("/qr.js",[&](const Request&, Response &r){r.set_content(qr,"text/javascript");});
        sv.Get("/stream",[&,token](const Request &q, Response &r){
            if(!auth(q,token)){r.status=403;return;}
            store.stream(q,r);
        });
    };
    base(local,admin,true);
    int port=cfg.value("port",8765);
    if(port==0 || !local.bind_to_port("127.0.0.1",port)){local.stop();port=local.bind_to_any_port("127.0.0.1");}
    if(port<=0)throw std::runtime_error("Cannot bind loopback");
    const std::string host="127.0.0.1:"+std::to_string(port);
    std::mutex sharing;
    std::unique_ptr<Server> remote;
    std::thread listener;
    std::string link;
    auto revoke=[&](){
        if(remote){
            remote->stop();
            if(listener.joinable())listener.join();
            remote.reset();
        }
        link.clear();
    };
    auto allowed=[&](const Request &q) {
        return auth(q,admin) && q.get_header_value("Host")==host &&
                q.get_header_value("Origin")=="http://"+host;
    };
    local.Post("/share",[&](const Request &q,Response &r){
        if(!allowed(q)){r.status=403;return;}
        auto d=input(q);
        std::lock_guard<std::mutex> lk(sharing);
        if(d.contains("enable")){
            revoke();
            if(d.at("enable").get<bool>()){
                const std::string token=d.at("key");
                if(ip.empty()||token.size()!=48||token.find_first_not_of("0123456789abcdef")!=std::string::npos){
                    r.status=400;return;
                }
                remote=std::make_unique<Server>();base(*remote,token,false);
                int p=8766;
                if(!remote->bind_to_port(ip,p)){remote->stop();p=remote->bind_to_any_port(ip);}
                if(p<=0){remote.reset();r.status=503;return;}
                listener=std::thread([&](){remote->listen_after_bind();});
                remote->wait_until_ready();
                link="http://"+ip+":"+std::to_string(p)+"/#"+token;
            }
        }
        reply(r,{{"url",link},{"ip",ip}});
    });
    local.Post("/publish",[&](const Request &q,Response &r){
        if(!auth(q,writer)||q.get_header_value("Host")!=host){r.status=403;return;}
        store.publish(q,r);
    });
    local.Post("/control",[&](const Request &q,Response &r){
        if(!allowed(q)){r.status=403;return;}
        auto msg=input(q);
        std::lock_guard<std::mutex> lk(store.mu);
        if (!store.meta.is_object() || !store.meta.value("control",false) || store.commands.size()>=24 || q.body.size()>1024) {
            r.status=409;return;
        }
        store.commands.push_back(msg);reply(r,{{"ok",true}});
    });
    std::thread desktop([&](){local.listen_after_bind();});
    local.wait_until_ready();
    std::cout << port << std::endl;
    // The parent process owns stdin. EOF ends both listeners.
    std::getline(std::cin,line);
    local.stop();desktop.join();
    revoke();
    return 0;
} catch(const std::exception &e) {
    std::cerr<<"NeuralScope: "<<e.what()<<std::endl;
    return 1;
}
