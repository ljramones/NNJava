// Compare observed causal attention with identical scalar, grouped-query attention on each engine's own Q, K and V.
#include <algorithm>
#include <bit>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>
namespace fs=std::filesystem;
std::vector<float> readv(const fs::path& p,size_t n,bool fp32) {
    std::ifstream in(p,std::ios::binary);in.exceptions(std::ios::failbit|std::ios::badbit);
    if(fs::file_size(p)!=n*(fp32?4:2))throw std::runtime_error("unexpected shape "+p.string());
    std::vector<float> x(n);
    if(fp32)in.read(reinterpret_cast<char*>(x.data()),4*n);
    else {std::vector<__fp16> h(n);in.read(reinterpret_cast<char*>(h.data()),2*n);for(size_t i=0;i<n;i++)x[i]=float(h[i]);}
    return x;
}
void replay(const fs::path& raw,const fs::path& out,bool native,int l,std::string doc,int pos) {
    const int H=32,K=8,D=128,T=512;
    auto dir=raw/doc/"trace";std::string ext=(native?".f32":".f16");auto file=[&](std::string prefix,std::string role){return dir/(prefix+"."+role+"-"+std::to_string(l)+ext);};
    auto k=readv(file("prefix","rope-Kcur"),T*K*D,native),v=readv(file("prefix","project-Vcur"),T*K*D,native),q=readv(file(std::to_string(pos),"rope-Qcur"),H*D,native);
    // Both runtime KV caches use half storage. The native graph probe observes values immediately before cache write.
    for(auto& a:k)a=float(__fp16(a));
    for(auto& a:v)a=float(__fp16(a));
    std::vector<float> result(H*D);
    for(int h=0;h<H;h++) {
        std::vector<double> scores(pos+1);int group=h/(H/K);
        for(int t=0;t<=pos;t++){
            double s=0;for(int i=0;i<D;i++)s+=double(q[h*D+i])*k[(t*K+group)*D+i];
            scores[t]=s/std::sqrt(double(D));
        }
        const double m=*std::max_element(scores.begin(),scores.end());double z=0;
        for(auto& s:scores){s=std::exp(s-m);z+=s;}
        for(int i=0;i<D;i++){double s=0;for(int t=0;t<=pos;t++)s+=scores[t]*v[(t*K+group)*D+i];
            result[h*D+i]=static_cast<float>(s/z);}
    }
    const auto outdir=out/(doc+"-"+std::to_string(pos)+(native?"-native":"-packed"));fs::create_directories(outdir);
    std::ofstream f(outdir/("attention-"+std::to_string(l)+".f32"),std::ios::binary);f.exceptions(std::ios::badbit|std::ios::failbit);
    f.write(reinterpret_cast<const char*>(result.data()),4*result.size());
}
int main(int argc,char** argv){try{if(argc<5)throw std::runtime_error("native-prefix-capture nn-capture outputs layers...");
    for(int i=4;i<argc;i++)for(bool native:{false,true})for(std::string doc:{"legal","technical"})for(int p:{63,(doc=="legal"?388:102)})
        replay(native?argv[1]:argv[2],argv[3],native,std::stoi(argv[i]),doc,p);
    }catch(const std::exception& ex){std::cerr<<ex.what()<<'\n';return 1;}}
