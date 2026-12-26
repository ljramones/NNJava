// Reuse the frozen Step 10 output writer and numerical dimension checks.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wreturn-type" // Original main has the language-defined implicit return.
#define main step10_reference_main
#include "../../step10/reference/capture.cpp"
#undef main
#pragma clang diagnostic pop
#include <map>
#include <tuple>

namespace {
constexpr int PREFIX = 512, TOTAL = 576;
const std::set<int> anchors{0,63,64,511,512,543,575};
struct ranked {
    int pos;
    float margin;
    std::vector<float> logits;
};
bool earlier(const ranked& a, const ranked& b) {
    return std::tie(a.margin,a.pos) < std::tie(b.margin,b.pos);
}
std::vector<int> fixture_ids(const fs::path& file, const llama_vocab* v) {
    std::ifstream stream(file);
    std::string line;
    require(bool(std::getline(stream,line)) && line=="position,input_token","token header");
    std::vector<int> ids;
    while(std::getline(stream,line)){
        int pos=-1,id=-1;char sep=0;
        std::istringstream s(line);
        s>>pos>>sep>>id;
        require(!s.fail() && s.eof() && sep==',' && pos==int(ids.size()) && id>=0 && id<width && !llama_vocab_is_eog(v,id),"bad input ID");
        ids.push_back(id);
    }
    require(ids.size()==TOTAL && ids[0]==llama_vocab_bos(v) && ids[0]==128000,"unexpected token sequence");
    return ids;
}
void document(llama_model* model,const fs::path& tokens,const fs::path& out) {
    auto ids=fixture_ids(tokens,llama_model_get_vocab(model));
    auto cp=llama_context_default_params();
    cp.n_ctx=TOTAL; cp.n_batch=cp.n_ubatch=PREFIX; cp.n_seq_max=1;
    cp.type_k=cp.type_v=GGML_TYPE_F16; cp.offload_kqv=true; cp.n_threads=cp.n_threads_batch=12;
    using Ctx=std::unique_ptr<llama_context,decltype(&llama_free)>;
    Ctx ctx(llama_init_from_model(model,cp),llama_free);
    require(ctx && llama_n_ctx_seq(ctx.get())>=TOTAL,"context initialization failed");
    fs::create_directories(out);
    std::ofstream margins(out/"margins.csv"), consumed(out/"tokens.csv"), summary(out/"logits.csv");
    for(auto* f:{&margins,&consumed,&summary}) f->exceptions(std::ios::failbit|std::ios::badbit);
    margins<<"position,top1,top2,margin\n"; margins<<std::setprecision(9);
    consumed<<"position,input_token\n"; summary<<"position,input_token,vocab,top1_id,top1_logit,file\n";
    std::map<int,std::vector<float>> kept;
    std::array<std::vector<ranked>,2> closest;
    auto b=llama_batch_init(PREFIX,0,1);
    for(int start=0;start<TOTAL;){
        int count=start==0?PREFIX:1;b.n_tokens=count;
        for(int j=0;j<count;j++) {
            b.token[j]=ids[start+j]; b.pos[j]=start+j; b.n_seq_id[j]=1; b.seq_id[j][0]=0; b.logits[j]=1;
        }
        require(llama_decode(ctx.get(),b)==0,"native decode failed"); llama_synchronize(ctx.get());
        require(llama_memory_seq_pos_max(llama_get_memory(ctx.get()),0)==start+count-1,"native KV progress");
        for(int j=0;j<count;j++){
            const int p=start+j;
            const float *x=llama_get_logits_ith(ctx.get(),j);
            require(x!=nullptr,"no full logits");
            int first=-1,second=-1;
            for(int i=0;i<width;i++){
                require(std::isfinite(x[i]),"nonfinite native logit");
                if(first<0 || x[i]>x[first]){second=first;first=i;}
                else if(second<0 || x[i]>x[second])second=i;
            }
            const float margin=x[first]-x[second];
            margins<<p<<','<<first<<','<<second<<','<<margin<<'\n';
            consumed<<b.pos[j]<<','<<b.token[j]<<'\n';
            if(anchors.count(p))kept.emplace(p,std::vector<float>(x,x+width));
            auto& best=closest[p>=PREFIX];
            ranked row{p,margin,{}};
            if(best.size()<4 || earlier(row,best.back())){
                row.logits.assign(x,x+width);
                best.push_back(std::move(row)); std::sort(best.begin(),best.end(),earlier);
                if(best.size()>4)best.pop_back();
            }
        }
        start+=count;
    }
    llama_batch_free(b);
    for(auto& group:closest)for(auto& row:group)kept.emplace(row.pos,std::move(row.logits));
    for(const auto& row:kept)save_logits(out,summary,row.first,ids[row.first],row.second.data());
}
}
// At fixed input length change only which prefix logits ggml is asked to return.
static void sparse(llama_model* model,const fs::path& tokens,const fs::path& retained,const fs::path& out) {
    auto ids=fixture_ids(tokens,llama_model_get_vocab(model));
    std::ifstream inventory(retained/"logits.csv");
    std::string row;
    require(bool(std::getline(inventory,row)),"Missing sealed inventory");
    std::vector<int> positions;
    while(std::getline(inventory,row)) {
        int pos=std::stoi(row.substr(0,row.find(',')));
        if(pos<PREFIX) positions.push_back(pos);
    }
    require(!positions.empty() && positions.back()==PREFIX-1,"Missing sealed prefix endpoint");
    auto cp=llama_context_default_params();
    cp.n_ctx=TOTAL;cp.n_batch=cp.n_ubatch=PREFIX;cp.n_seq_max=1;
    cp.type_k=cp.type_v=GGML_TYPE_F16;cp.offload_kqv=true;cp.n_threads=cp.n_threads_batch=12;
    using Ctx=std::unique_ptr<llama_context,decltype(&llama_free)>;
    Ctx ctx(llama_init_from_model(model,cp),llama_free);
    require(ctx && llama_n_ctx_seq(ctx.get())>=TOTAL,"Context unavailable");
    auto batch=llama_batch_init(PREFIX,0,1);
    auto eval=[&](const std::vector<int>& wanted,const fs::path& destination,std::ofstream& summary) {
        llama_memory_clear(llama_get_memory(ctx.get()),true);
        llama_synchronize(ctx.get());
        require(llama_memory_seq_pos_max(llama_get_memory(ctx.get()),0)==-1,"Uncleared prefix");
        batch.n_tokens=PREFIX;
        for(int i=0;i<PREFIX;i++){
            batch.pos[i]=i;batch.token[i]=ids[i];batch.n_seq_id[i]=1;batch.seq_id[i][0]=0;
            batch.logits[i]=std::binary_search(wanted.begin(),wanted.end(),i);
        }
        require(llama_decode(ctx.get(),batch)==0,"Sparse native decode failed");llama_synchronize(ctx.get());
        require(llama_memory_seq_pos_max(llama_get_memory(ctx.get()),0)==PREFIX-1,"Incomplete sparse prefix");
        for(int pos:wanted)save_logits(destination,summary,pos,ids[pos],llama_get_logits_ith(ctx.get(),pos));
    };
    for (auto mode:{"sparse","single"}) {
        fs::path dest=out/mode;fs::create_directories(dest);
        std::ofstream summary(dest/"logits.csv");summary.exceptions(std::ios::badbit|std::ios::failbit);
        summary<<"position,input_token,vocab,top1_id,top1_logit,file\n";
        if(std::string(mode)=="sparse") eval(positions,dest,summary);
        else for(int pos:positions) eval({pos},dest,summary);
    }
    llama_batch_free(batch);
}
#include "head.inc"
int main(int argc,char** argv) {
    try {
        require(argc==4 || argc==5 || (argc==6 && std::string(argv[5])=="head"),"usage: native GGUF INPUT_DIR OUTPUT_DIR [SEALED_NATIVE]");
        const char* fd=std::getenv("DYNAMISGPU_BENCHMARK_LOCK_FD");
        require(fd && std::atoi(fd)>2 && fcntl(std::atoi(fd),F_GETFD)!=-1,"benchmark lock required");
        ggml_backend_load_all_from_path("/opt/homebrew/opt/ggml/libexec");
        llama_backend_init();
        ggml_backend_dev_t metal=nullptr;
        for(size_t i=0;i<ggml_backend_dev_count();i++){
            auto d=ggml_backend_dev_get(i);
            std::string reg=ggml_backend_reg_name(ggml_backend_dev_backend_reg(d));
            if((reg=="Metal"||reg=="MTL") && std::string(ggml_backend_dev_description(d)).find("M4 Max")!=std::string::npos)metal=d;
        }
        require(metal!=nullptr,"M4 Max Metal required");
        ggml_backend_dev_t devices[]={metal,nullptr};
        auto mp=llama_model_default_params();mp.devices=devices;mp.n_gpu_layers=-1;
        using Model=std::unique_ptr<llama_model,decltype(&llama_model_free)>;
        Model model(llama_model_load_from_file(argv[1],mp),llama_model_free);
        require(model && llama_vocab_n_tokens(llama_model_get_vocab(model.get()))==width && llama_model_n_layer(model.get())==32,"unexpected model");
        if(argc==6) head_weights(argv[1],fs::path(argv[3])/"weights");
        for(auto doc:{"narrative","legal","technical"}) {
            auto token_file=fs::path(argv[2])/(std::string(doc)+".csv");
            if(argc==6) {
                if (std::string(doc)=="narrative") continue;
                head_probe(model.get(),token_file,std::string(doc)=="legal"?388:102,fs::path(argv[3])/doc);
            } else if(argc==4) document(model.get(),token_file,fs::path(argv[3])/doc);
            else sparse(model.get(),token_file,fs::path(argv[4])/doc,fs::path(argv[3])/doc);
            std::cout<<"native-complete "<<doc<<std::endl;
        }
        model.reset();llama_backend_free();
    } catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
