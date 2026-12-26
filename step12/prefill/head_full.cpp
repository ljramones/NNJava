// Replay the Q6_K vocabulary head with four frozen input vectors on CPU, using one shared dot product.
#include <ggml.h>
#include <gguf.h>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
constexpr int hidden=4096, vocab=128256;
const std::array<std::string,4> names{"legal-native","legal-packed","technical-native","technical-packed"};
void require(bool condition, const char* label) {
    if (!condition) throw std::runtime_error(label);
}
int main(int argc,char** argv) {
    try {
        require(argc==4,"head_full GGUF NORMALIZED_F32_DIRECTORY OUTPUT_DIRECTORY");
        const fs::path src(argv[2]),out(argv[3]);
        using Header=std::unique_ptr<gguf_context,decltype(&gguf_free)>;
        Header file(gguf_init_from_file(argv[1],{true,nullptr}),gguf_free);
        require(bool(file),"GGUF header");
        auto index=gguf_find_tensor(file.get(),"output.weight");
        require(index>=0 && gguf_get_tensor_type(file.get(),index)==GGML_TYPE_Q6_K,"Q6_K vocabulary head required");
        size_t bytes=ggml_row_size(GGML_TYPE_Q6_K,hidden);
        require(gguf_get_tensor_size(file.get(),index)==bytes*vocab,"Vocabulary head shape");
        auto decode=ggml_get_type_traits(GGML_TYPE_Q6_K)->to_float;
        require(decode!=nullptr,"GGML Q6_K CPU decode unavailable");
        std::array<std::array<float,hidden>,4> inputs;
        std::array<std::vector<float>,4> logits;
        for (size_t arm=0;arm<inputs.size();arm++) {
            fs::path vector=src/(names[arm]+".f32");
            require(fs::file_size(vector)==sizeof(float)*hidden,"Normalized input shape");
            std::ifstream in(vector,std::ios::binary);
            in.exceptions(std::ios::failbit | std::ios::badbit);
            in.read(reinterpret_cast<char*>(inputs[arm].data()),sizeof(float)*hidden);
            logits[arm].resize(vocab);
        }
        std::ifstream raw(argv[1],std::ios::binary);
        raw.exceptions(std::ios::badbit | std::ios::failbit);
        raw.seekg(gguf_get_data_offset(file.get())+gguf_get_tensor_offset(file.get(),index));
        std::array<float,hidden> weights;
        std::vector<char> row(bytes);
        for (int token=0;token<vocab;token++) {
            raw.read(row.data(),bytes);
            decode(row.data(),weights.data(),hidden);
            std::array<double,4> sums{};
            for (int i=0;i<hidden;i++) {
                const double w=weights[i];
                for (size_t arm=0;arm<sums.size();arm++) sums[arm] += w*inputs[arm][i];
            }
            for (size_t arm=0;arm<sums.size();arm++) {
                require(std::isfinite(sums[arm]),"Non-finite canonical vocabulary output");
                logits[arm][token]=static_cast<float>(sums[arm]);
            }
        }
        fs::create_directory(out);
        for (size_t arm=0;arm<logits.size();arm++) {
            std::ofstream f(out/(names[arm]+".f32"),std::ios::binary);
            f.exceptions(std::ios::badbit | std::ios::failbit);
            f.write(reinterpret_cast<const char*>(logits[arm].data()),sizeof(float)*vocab);
        }
    } catch (const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
