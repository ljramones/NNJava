// Replay four positions for native and NNJava with identical decoded GGUF weights and a double accumulator.
#include <ggml.h>
#include <gguf.h>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
namespace fs=std::filesystem;
template<class T>void check(T ok,const std::string& msg){if(!ok)throw std::runtime_error(msg);}
struct Engine {
    std::unique_ptr<gguf_context,decltype(&gguf_free)> header;
    std::ifstream f;
    fs::path inputs,outputs;
    std::array<std::string,8> groups{"legal-63-native","legal-63-packed","legal-388-native","legal-388-packed","technical-63-native","technical-63-packed","technical-102-native","technical-102-packed"};
    Engine(const std::string& model,fs::path i,fs::path o):header(gguf_init_from_file(model.c_str(),{true,nullptr}),gguf_free),f(model,std::ios::binary),inputs(i),outputs(o){check(bool(header),"GGUF"); f.exceptions(std::ios::badbit|std::ios::failbit);}
    std::vector<float> load(const std::string& g,const std::string& k,int n){
        auto path=inputs/g/(k+".f32");check(fs::file_size(path)==4*size_t(n),"input width "+path.string());std::vector<float> v(n);
        std::ifstream in(path,std::ios::binary);in.exceptions(std::ios::failbit|std::ios::badbit);in.read(reinterpret_cast<char*>(v.data()),4*n);return v;
    }
    std::vector<float> vector(const std::string& name,int n) {
        auto id=gguf_find_tensor(header.get(),name.c_str());check(id>=0,"tensor "+name);
        check(gguf_get_tensor_type(header.get(),id)==GGML_TYPE_F32&&gguf_get_tensor_size(header.get(),id)==size_t(4*n),"vector shape "+name);
        f.seekg(gguf_get_data_offset(header.get())+gguf_get_tensor_offset(header.get(),id));
        std::vector<float> values(n);f.read(reinterpret_cast<char*>(values.data()),4*n);return values;
    }
    void save(const std::string& group,const std::string& stage,const std::vector<float>& values){
        auto dir=outputs/group;fs::create_directories(dir);std::ofstream file(dir/(stage+".f32"),std::ios::binary);
        file.exceptions(std::ios::badbit|std::ios::failbit); file.write(reinterpret_cast<const char*>(values.data()),4*values.size());
    }
    void pointwise(int layer) {
        const auto no=std::to_string(layer);auto prev=layer==0?"embd":"l_out-"+std::to_string(layer-1);
        const auto eps=gguf_get_val_f32(header.get(),gguf_find_key(header.get(),"llama.attention.layer_norm_rms_epsilon"));
        const auto theta=gguf_get_val_f32(header.get(),gguf_find_key(header.get(),"llama.rope.freq_base"));
        auto factors=vector("rope_freqs.weight",64);
        for(std::string name:{"attn_norm","ffn_norm"}) {
            auto gamma=vector("blk."+no+"."+name+".weight",4096);
            for(auto& group:groups){
                auto xs=load(group,name=="attn_norm"?prev:"ffn_inp-"+no,4096);
                double sum=0;for(double v:xs)sum+=v*v;double scale=1/std::sqrt(eps+sum/4096);
                for(size_t i=0;i<xs.size();i++)xs[i]=static_cast<float>(xs[i]*scale*gamma[i]);
                save(group,name+"-"+no,xs);
            }
        }
        for(std::string kind:{"Qcur","Kcur"}){
            int width=kind=="Qcur"?4096:1024;
            for(auto& group:groups) {
                auto xs=load(group,"project-"+kind+"-"+no,width);
                int pos=std::stoi(group.substr(group.find('-')+1));
                for(int i=0;i<width;i+=2) {
                    int j=i%128/2;double angle=pos*std::pow(double(theta),-2.0*j/128)/factors[j];
                    double x=xs[i],y=xs[i+1],c=std::cos(angle),s=std::sin(angle);
                    xs[i]=static_cast<float>(x*c-y*s);xs[i+1]=static_cast<float>(x*s+y*c);
                }
                save(group,"rope-"+kind+"-"+no,xs);
            }
        }
    }
    void project(int layer,const std::string& weight,int k,int n,const std::string& x,const std::string& stage,const std::string& add="",const std::string& mul=""){
        auto index=gguf_find_tensor(header.get(),("blk."+std::to_string(layer)+"."+weight+".weight").c_str());check(index>=0,"matrix lookup");
        auto type=gguf_get_tensor_type(header.get(),index);auto traits=ggml_get_type_traits(type);check(traits->to_float,"ggml dequantizer");
        auto rowbytes=ggml_row_size(type,k);check(gguf_get_tensor_size(header.get(),index)==size_t(n)*rowbytes,"gguf weight geometry "+weight);
        f.seekg(gguf_get_data_offset(header.get())+gguf_get_tensor_offset(header.get(),index));
        std::array<std::vector<float>,8> activations,residual,gating,products;
        for(size_t j=0;j<groups.size();j++){activations[j]=load(groups[j],x,k); if(!add.empty())residual[j]=load(groups[j],add,n);if(!mul.empty())gating[j]=load(groups[j],mul,n);products[j].resize(n);}
        // Interleave the eight dot products for one weight row; each preserves input index summation order.
        std::vector<std::array<double,8>> act(k);
        for(int t=0;t<k;t++)for(size_t j=0;j<groups.size();j++)act[t][j]=activations[j][t];
        std::vector<char> code(rowbytes);std::vector<float> weights(k);
        for(int y=0;y<n;y++){
            f.read(code.data(),rowbytes);traits->to_float(code.data(),weights.data(),k);std::array<double,8> sum{};
            for(int t=0;t<k;t++){double w=weights[t];for(size_t j=0;j<8;j++)sum[j]+=w*act[t][j];}
            for(size_t j=0;j<8;j++){
                double value=sum[j];if(!add.empty())value+=residual[j][y];if(!mul.empty())value=value/(1+std::exp(-value))*gating[j][y];
                check(std::isfinite(value),"non-finite result");products[j][y]=static_cast<float>(value);
            }
        }
        for(size_t j=0;j<8;j++){auto dir=outputs/groups[j];fs::create_directories(dir);std::ofstream file(dir/(stage+".f32"),std::ios::binary);file.exceptions(std::ios::failbit|std::ios::badbit);file.write(reinterpret_cast<const char*>(products[j].data()),4*n);}
    }
};
int main(int argc,char** argv){try{check(argc>=5,"model input output layers..."); Engine e(argv[1],argv[2],argv[3]);
    for(int i=4;i<argc;i++){int l=std::stoi(argv[i]);check(l>=0&&l<32,"layer");auto s=[&](std::string x){return x+"-"+std::to_string(l);};
        e.pointwise(l);
        e.project(l,"attn_q",4096,4096,s("attn_norm"),s("project-Qcur"));
        e.project(l,"attn_k",4096,1024,s("attn_norm"),s("project-Kcur"));
        e.project(l,"attn_v",4096,1024,s("attn_norm"),s("project-Vcur"));
        if(fs::is_regular_file(e.inputs/e.groups[0]/(s("attention")+".f32"))) e.project(l,"attn_output",4096,4096,s("attention"),s("ffn_inp"),l==0?"embd":("l_out-"+std::to_string(l-1)));
        e.project(l,"ffn_up",4096,14336,s("ffn_norm"),s("ffn_up"));
        e.project(l,"ffn_gate",4096,14336,s("ffn_norm"),s("ffn_swiglu"),"",s("ffn_up"));
        e.project(l,"ffn_down",14336,4096,s("ffn_swiglu"),s("l_out"),s("ffn_inp"));std::cout<<"layer "<<l<<" complete"<<std::endl;
    }
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
