// Reconstruct the four actual embedding rows from the checkpoint, independently of either runtime's graph.
#include <ggml.h>
#include <gguf.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <vector>
#include <stdexcept>
namespace fs=std::filesystem;
int main(int argc,char** argv){try{if(argc!=4)throw std::runtime_error("model native-token-root output");
    std::unique_ptr<gguf_context,decltype(&gguf_free)> header(gguf_init_from_file(argv[1],{true,nullptr}),gguf_free);
    if(!header)throw std::runtime_error("GGUF metadata"); auto index=gguf_find_tensor(header.get(),"token_embd.weight");if(index<0)throw std::runtime_error("token embedding missing");
    auto type=gguf_get_tensor_type(header.get(),index);auto row=ggml_row_size(type,4096);
    if(gguf_get_tensor_size(header.get(),index)!=size_t(128256)*row)throw std::runtime_error("embedding shape");
    std::ifstream f(argv[1],std::ios::binary);f.exceptions(std::ios::badbit|std::ios::failbit);std::vector<char> packed(row);std::vector<float> x(4096);
    auto dequant=ggml_get_type_traits(type)->to_float;if(!dequant)throw std::runtime_error("embedding type");
    for(std::string doc:{"technical","legal"}){
        fs::path dir=fs::path(argv[3])/doc;fs::create_directories(dir);std::ifstream in(fs::path(argv[2])/doc/"tokens.csv");std::string s;
        std::getline(in,s);int last=doc=="legal"?388:102;
        for(int pos=0;pos<=last;pos++){
            if(!std::getline(in,s))throw std::runtime_error("token missing"); auto comma=s.find(','); if(std::stoi(s.substr(0,comma))!=pos)throw std::runtime_error("token order");
            if(pos!=63 && pos!=last)continue;int id=std::stoi(s.substr(comma+1));
            f.seekg(gguf_get_data_offset(header.get())+gguf_get_tensor_offset(header.get(),index)+id*row);
            f.read(packed.data(),row);dequant(packed.data(),x.data(),4096);
            std::ofstream out(dir/(std::to_string(pos)+".embd.f32"),std::ios::binary);out.exceptions(std::ios::badbit|std::ios::failbit);out.write(reinterpret_cast<char*>(x.data()),4*x.size());
            std::cout<<doc<<" "<<pos<<" "<<id<<" "<<ggml_type_name(type)<<'\n';
        }
    }
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
