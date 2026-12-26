#include <llama.h>
#include <ggml-backend.h>
#include <ggml.h>
#include <gguf.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
namespace fs=std::filesystem;
static void need(bool ok,const std::string& s){if(!ok)throw std::runtime_error(s);}
static void bytes(const fs::path& p,const void* ptr,size_t n){std::ofstream f(p,std::ios::binary);f.exceptions(std::ios::badbit|std::ios::failbit);f.write(static_cast<const char*>(ptr),n);}
static int suffix(const std::string& s){auto n=s.rfind('-');return n==std::string::npos?-1:std::atoi(s.c_str()+n+1);}
struct Rows {
    fs::path path;
    std::array<int,2> positions;
    std::ofstream index, graph;
    std::map<std::string,int> hits;
    std::string error;
    std::set<int> checkpoints{0,7,15,23,30,31};
    static bool in_list(const char* key,const std::string& needle) {
        auto p=std::getenv(key);if(!p)return false;
        std::string list=","+std::string(p)+",";
        return list.find(","+needle+",")!=std::string::npos;
    }
    explicit Rows(fs::path p,std::array<int,2> pos):path(std::move(p)),positions(pos),index(path/"index.csv"){
        if(std::getenv("STEP13_DISCOVER"))graph.open(path/"graph.tsv");
        index<<"name,op,layer,width,rows,nb1,nb2\n";
    }
    static std::string matched(const ggml_tensor* t){
        std::string name=t->name;
        if(name=="embd"||name=="result_norm")return name;
        if(name.starts_with("ffn_inp-")||name.starts_with("l_out-")||
           name.starts_with("attn_norm-")||name.starts_with("ffn_norm-")||
           name.starts_with("ffn_up-")||name.starts_with("ffn_swiglu-"))return name;
        if((name.starts_with("Qcur-")||name.starts_with("Kcur-")||name.starts_with("Vcur-"))
                && (t->op==GGML_OP_MUL_MAT||t->op==GGML_OP_ROPE))
            return (t->op==GGML_OP_ROPE?"rope-":"project-")+name;
        if(t->op==GGML_OP_FLASH_ATTN_EXT&&t->src[1]){
            auto key=std::string(t->src[1]->name);
            auto idx=key.find("cache_k_l");if(idx!=std::string::npos)return "attention-"+std::to_string(std::atoi(key.c_str()+idx+9));
        }
        return "";
    }
    static bool callback(ggml_tensor* t,bool ask,void* user){
        auto& self=*static_cast<Rows*>(user);
        if(ask && self.graph.is_open()){
            self.graph<<t->name<<'\t'<<ggml_op_desc(t)<<'\t'<<ggml_type_name(t->type);
            for(int j=0;j<4;j++) self.graph<<'\t'<<t->ne[j]<<':'<<t->nb[j];
            for(int j=0;j<4 && t->src[j];j++) self.graph<<'\t'<<t->src[j]->name;
            self.graph<<'\n';
        }
        auto name=matched(t);
        if(std::getenv("STEP13_NATIVE_ONLY") && !in_list("STEP13_NATIVE_ONLY",name))name="";
        if(ask)return !name.empty();
        if(name.empty())return true;
        try{
            int l=suffix(name);
            int64_t width=ggml_nelements(t)/512;
            need(t->type==GGML_TYPE_F32 && ggml_nelements(t)==width*512 && width>0 && ggml_is_contiguous(t),
                 "unexpected layout: "+name);
            need(++self.hits[name]==1,"repeat "+name);
            self.index<<name<<','<<ggml_op_desc(t)<<','<<l<<','<<width<<','<<512<<','<<t->nb[1]<<','<<t->nb[2]<<"\n";
            std::vector<float> row(width);
            for(int position:self.positions){
                ggml_backend_tensor_get(t,row.data(),width*position*4,width*4);
                bytes(self.path/(std::to_string(position)+"."+name+".f32"),row.data(),width*4);
            }
            if((name.starts_with("l_out-") && self.checkpoints.contains(l)) || in_list("STEP13_NATIVE_FULL",name)){
                std::vector<float> full(ggml_nelements(t));
                ggml_backend_tensor_get(t,full.data(),0,full.size()*4);
                bytes(self.path/("prefix."+name+".f32"),full.data(),full.size()*4);
            }
        }catch(const std::exception& ex){self.error=ex.what();return false;}
        return true;
    }
};
static void evaluate(llama_model* model,const fs::path& ref,const fs::path& out,const std::string& doc,int pos,bool traced){
    fs::create_directories(out);std::ifstream ids(ref/doc/"tokens.csv");std::string line;
    std::getline(ids,line);need(line=="position,input_token","invalid tokens");
    auto p=llama_context_default_params();p.n_ctx=576;p.n_batch=p.n_ubatch=512;p.n_seq_max=1;p.type_k=p.type_v=GGML_TYPE_F16;
    p.offload_kqv=true;p.n_threads=p.n_threads_batch=12;
    Rows obs(out,{pos,63});if(traced){p.cb_eval=Rows::callback;p.cb_eval_user_data=&obs;}
    auto context=std::unique_ptr<llama_context,decltype(&llama_free)>(llama_init_from_model(model,p),llama_free);
    need(bool(context),"context initialization");
    auto b=llama_batch_init(512,0,1);b.n_tokens=512;
    for(int i=0;i<512;i++){
        need(bool(std::getline(ids,line)),"missing input");auto k=line.find(',');
        need(k!=std::string::npos && std::stoi(line.substr(0,k))==i,"input order");b.token[i]=std::stoi(line.substr(k+1));
        b.pos[i]=i;b.n_seq_id[i]=1;b.seq_id[i][0]=0;b.logits[i]=true;
    }
    int rc=llama_decode(context.get(),b);llama_synchronize(context.get());need(obs.error.empty(),obs.error);need(rc==0,"llama_decode");
    for(int k:obs.positions){
        auto x=llama_get_logits_ith(context.get(),k);need(x,"missing logits");bytes(out/("logits-"+std::to_string(k)+".f32"),x,128256*4);
    }
    if(traced && !std::getenv("STEP13_NATIVE_ONLY")){need(obs.hits.count("result_norm") && obs.hits.count("l_out-31") && obs.hits.count("l_out-0") && obs.hits.count("embd"),"missing required capture");}
    llama_batch_free(b);
}
int main(int argc,char** argv){
    try{
        need(argc==4,"trace model ref-root out");auto fd=std::getenv("DYNAMISGPU_BENCHMARK_LOCK_FD");need(fd&&fcntl(std::atoi(fd),F_GETFD)!=-1,"lock");
        ggml_backend_load_all_from_path("/opt/homebrew/opt/ggml/libexec");llama_backend_init();
        ggml_backend_dev_t metal=nullptr;
        for(size_t i=0;i<ggml_backend_dev_count();i++){auto d=ggml_backend_dev_get(i);auto reg=std::string(ggml_backend_reg_name(ggml_backend_dev_backend_reg(d)));if((reg=="Metal"||reg=="MTL")&&std::string(ggml_backend_dev_description(d)).find("M4 Max")!=std::string::npos)metal=d;}
        need(metal,"M4 Max Metal");ggml_backend_dev_t devices[]={metal,nullptr};auto mp=llama_model_default_params();mp.devices=devices;mp.n_gpu_layers=-1;
        auto model=std::unique_ptr<llama_model,decltype(&llama_model_free)>(llama_model_load_from_file(argv[1],mp),llama_model_free);
        need(model&&llama_model_n_layer(model.get())==32&&llama_vocab_n_tokens(llama_model_get_vocab(model.get()))==128256,"model");
        for(std::string doc:{"legal","technical"})for(bool observed:{false,true}){
            auto out=fs::path(argv[3])/doc/(observed?"trace":"ordinary");
            evaluate(model.get(),argv[2],out,doc,doc=="legal"?388:102,observed);
            std::cout<<doc<<" "<<observed<<" captured"<<std::endl;
        }
        model.reset();llama_backend_free();
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
