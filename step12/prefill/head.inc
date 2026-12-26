// Native diagnostic on the two frozen prefix divergences. Select one final 4096-value output vector.
#include <gguf.h>
struct HeadObserver {
    std::vector<float> normalized;
    int hits = 0;
    bool invalid = false;
    static bool capture(ggml_tensor* tensor, bool ask, void* user) {
        if (ask) return std::string(tensor->name) == "result_norm";
        auto& self = *static_cast<HeadObserver*>(user);
        if (++self.hits != 1 || std::string(tensor->name) != "result_norm" || tensor->type != GGML_TYPE_F32 ||
            tensor->ne[0] != 4096 || ggml_nelements(tensor) != 4096 || !ggml_is_contiguous(tensor)) {
            self.invalid = true;
            return false;
        }
        self.normalized.resize(4096);
        ggml_backend_tensor_get(tensor, self.normalized.data(), 0, self.normalized.size()*sizeof(float));
        return true;
    }
};
static void dump_f32(const fs::path& file, const float* values, size_t count) {
    std::ofstream output(file, std::ios::binary);
    output.exceptions(std::ios::badbit | std::ios::failbit);
    output.write(reinterpret_cast<const char*>(values), count*sizeof(float));
}
static void head_weights(const char* path, const fs::path& out) {
    using Gguf=std::unique_ptr<gguf_context,decltype(&gguf_free)>;
    Gguf f(gguf_init_from_file(path,{true,nullptr}),gguf_free);
    require(bool(f),"Cannot open GGUF header");
    int64_t ix=gguf_find_tensor(f.get(),"output.weight");
    require(ix>=0 && gguf_get_tensor_type(f.get(),ix)==GGML_TYPE_Q6_K,"Unexpected head storage");
    auto row_bytes=ggml_row_size(GGML_TYPE_Q6_K,4096);
    require(gguf_get_tensor_size(f.get(),ix)==row_bytes*width,"Head shape");
    auto decode=ggml_get_type_traits(GGML_TYPE_Q6_K)->to_float;
    require(decode!=nullptr,"Missing GGML Q6_K CPU dequantizer");
    std::ifstream raw(path,std::ios::binary);
    raw.exceptions(std::ios::failbit | std::ios::badbit);
    std::vector<char> row(row_bytes);
    std::vector<float> weights(4096);
    fs::create_directories(out);
    for (int id: {374,33511,220,578}) {
        raw.seekg(gguf_get_data_offset(f.get())+gguf_get_tensor_offset(f.get(),ix)+size_t(id)*row_bytes);
        raw.read(row.data(),row_bytes);
        decode(row.data(),weights.data(),weights.size());
        dump_f32(out/(std::to_string(id)+".f32"),weights.data(),weights.size());
    }
}
static void head_probe(llama_model* model, const fs::path& tokens, int pos, const fs::path& out) {
    fs::create_directories(out);
    auto ids=fixture_ids(tokens,llama_model_get_vocab(model));
    for (bool observed: {false,true}) {
        HeadObserver observer;
        auto cp=llama_context_default_params();
        cp.n_ctx=TOTAL;cp.n_batch=cp.n_ubatch=PREFIX;cp.n_seq_max=1;
        cp.type_k=cp.type_v=GGML_TYPE_F16;cp.offload_kqv=true;cp.n_threads=cp.n_threads_batch=12;
        if (observed) {cp.cb_eval=HeadObserver::capture;cp.cb_eval_user_data=&observer;}
        using Ctx=std::unique_ptr<llama_context,decltype(&llama_free)>;
        Ctx ctx(llama_init_from_model(model,cp),llama_free);
        require(ctx && llama_n_ctx_seq(ctx.get())>=TOTAL,"No head probe context");
        auto b=llama_batch_init(PREFIX,0,1);b.n_tokens=PREFIX;
        for (int i=0;i<PREFIX;i++) {
            b.pos[i]=i;b.token[i]=ids[i];b.n_seq_id[i]=1;b.seq_id[i][0]=0;b.logits[i]=i==pos;
        }
        require(llama_decode(ctx.get(),b)==0,"Head probe decode failed");
        llama_synchronize(ctx.get());
        require(llama_memory_seq_pos_max(llama_get_memory(ctx.get()),0)==PREFIX-1,"Incomplete head probe prefix");
        const float* logits=llama_get_logits_ith(ctx.get(),pos);
        require(logits!=nullptr,"Missing original logits");
        dump_f32(out/(observed?"observed.f32":"ordinary.f32"),logits,width);
        if (observed) {
            require(observer.hits==1 && !observer.invalid,"Unexpected result_norm capture geometry or count");
            dump_f32(out/"result_norm.f32",observer.normalized.data(),observer.normalized.size());
        }
        llama_batch_free(b);
    }
}
