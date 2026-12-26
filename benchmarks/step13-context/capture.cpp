#include "ggml-backend.h"
#include "llama.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <cstring>
#include <cstdlib>
#include <sstream>
#include <unistd.h>
#include <fcntl.h>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
int prompt_size = 4096;
constexpr int decode_steps = 128, width = 128256, chunk_size = 512;
const std::set<int> selected{0, 63, 64, 511, 4095, 4096, 4159, 4160, 4223};

void require(bool ok, const std::string & reason) {
    if (!ok) throw std::runtime_error(reason);
}

std::vector<llama_token> read_ids(const fs::path & source, const llama_vocab * vocab) {
    std::ifstream file(source);
    std::string row;
    require(std::getline(file, row) && row == "position,input_token", "token CSV header mismatch");
    std::vector<llama_token> ids;
    while (std::getline(file, row)) {
        std::istringstream fields(row);
        int position, id; char comma;
        require((fields >> position >> comma >> id).eof() && !fields.fail() && comma == ',' &&
                position == static_cast<int>(ids.size()) && id >= 0 && id < width &&
                !llama_vocab_is_eog(vocab, id), "invalid teacher-forced input row");
        ids.push_back(id);
    }
    require(ids.size() == static_cast<size_t>(prompt_size + decode_steps) && ids[0] == llama_vocab_bos(vocab) && ids[0] == 128000,
            "expected BOS plus frozen fixture");
    return ids;
}

void save_logits(const fs::path & out, std::ofstream & summary, int pos, llama_token input, const float * values) {
    require(values != nullptr, "missing requested logit row");
    int best = 0;
    for (int i = 0; i < width; ++i) {
        require(std::isfinite(values[i]), "non-finite reference logit");
        if (values[i] > values[best]) best = i;
    }
    const auto filename = "logits-" + std::to_string(pos) + ".f32";
    std::ofstream file(out / filename, std::ios::binary);
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file.write(reinterpret_cast<const char *>(values), width * sizeof(float));
    file.close();
    summary << pos << ',' << input << ',' << width << ',' << best << ','
            << std::setprecision(9) << values[best] << ',' << filename << '\n';
}

void run(const std::string & mode, const fs::path & model_path, const fs::path & id_path, const fs::path & out) {
    const uint16_t endian_check = 1;
    require(*reinterpret_cast<const uint8_t *>(&endian_check) == 1
            && sizeof(float) == 4 && std::numeric_limits<float>::is_iec559, "requires IEEE binary32 little endian");
    const char * lock_fd = std::getenv("DYNAMISGPU_BENCHMARK_LOCK_FD");
    require(lock_fd && std::atoi(lock_fd) > 2 && fcntl(std::atoi(lock_fd), F_GETFD) != -1, "missing inherited benchmark lock");
    ggml_backend_load_all_from_path("/opt/homebrew/opt/ggml/libexec");
    llama_backend_init();
    ggml_backend_dev_t metal = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto dev = ggml_backend_dev_get(i);
        std::string registry = ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev));
        std::string desc = ggml_backend_dev_description(dev);
        std::cerr << "reference-device " << registry << ' ' << ggml_backend_dev_name(dev) << ' ' << desc << '\n';
        if ((registry == "Metal" || registry == "MTL") && desc.find("M4 Max") != std::string::npos) metal = dev;
    }
    require(metal != nullptr, "required M4 Max Metal device is unavailable");
    ggml_backend_dev_t devices[] = {metal, nullptr};
    auto mp = llama_model_default_params();
    mp.devices = devices;
    mp.n_gpu_layers = -1;
    using Model = std::unique_ptr<llama_model, decltype(&llama_model_free)>;
    Model model(llama_model_load_from_file(model_path.c_str(), mp), llama_model_free);
    require(model != nullptr, "model load failed");
    const llama_vocab * vocab = llama_model_get_vocab(model.get());
    require(llama_vocab_n_tokens(vocab) == width && llama_model_n_layer(model.get()) == 32, "unexpected model dimensions");
    auto ids = read_ids(id_path, vocab);

    auto cp = llama_context_default_params();
    cp.n_ctx = prompt_size + decode_steps;
    cp.n_batch = cp.n_ubatch = chunk_size;
    cp.n_seq_max = 1;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    cp.offload_kqv = true;
    cp.n_threads = cp.n_threads_batch = 12;
    using Ctx = std::unique_ptr<llama_context, decltype(&llama_free)>;
    Ctx ctx(llama_init_from_model(model.get(), cp), llama_free);
    require(ctx != nullptr && llama_n_ctx_seq(ctx.get()) >= ids.size(), "context is too small");

    auto batch = llama_batch_init(chunk_size, 0, 1);
    auto eval = [&](int first, int n, bool select_rows) {
        batch.n_tokens = n;
        for (int j = 0; j < n; ++j) {
            int pos = first + j;
            batch.token[j] = ids[pos];
            batch.pos[j] = pos;
            batch.n_seq_id[j] = 1;
            batch.seq_id[j][0] = 0;
            batch.logits[j] = j == n - 1 || (select_rows && selected.count(pos));
        }
        require(llama_decode(ctx.get(), batch) == 0, "decode failed at " + std::to_string(first));
        llama_synchronize(ctx.get());
    };
    auto kv_at = [&](int pos) {
        require(llama_memory_seq_pos_max(llama_get_memory(ctx.get()), 0) == pos, "KV position mismatch");
    };
    if (mode == "capture") {
        std::ofstream summary(out / "logits.csv");
        summary.exceptions(std::ios::failbit | std::ios::badbit);
        summary << "position,input_token,vocab,top1_id,top1_logit,file\n";
        std::ofstream consumed(out / "tokens.csv");
        consumed.exceptions(std::ios::failbit | std::ios::badbit);
        consumed << "position,input_token\n";
        for (int first = 0; first < static_cast<int>(ids.size());) {
            const int n = first < prompt_size ? chunk_size : 1;
            eval(first, n, true);
            kv_at(first + n - 1);
            for (int j = 0; j < n; ++j) {
                consumed << batch.pos[j] << ',' << batch.token[j] << '\n';
                if (selected.count(batch.pos[j])) save_logits(out, summary, batch.pos[j], batch.token[j], llama_get_logits_ith(ctx.get(), j));
            }
            first += n;
        }
        consumed.close();
        summary.close();
        std::cout << "reference-complete positions=" << selected.size() << " vocab=" << width << " prefill=4096 advancing=128\n";
    } else {
        using Clock = std::chrono::steady_clock;
        auto ns = [](auto begin, auto end) { return std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count(); };
        auto reset = [&]() {
            llama_memory_clear(llama_get_memory(ctx.get()), true);
            llama_synchronize(ctx.get());
            kv_at(-1);
        };
        std::vector<float> output(width);
        auto host_logits = [&](int idx) {
            float * ptr = llama_get_logits_ith(ctx.get(), idx);
            require(ptr, "missing logits");
            std::memcpy(output.data(), ptr, output.size() * sizeof(float));
            // Expose the whole copied array to the compiler, exactly as a Java caller could access its returned array.
            asm volatile("" : : "r"(output.data()) : "memory");
            require(std::isfinite(output[0]), "nonfinite output");
        };
        if (mode == "context") {
            const auto before = Clock::now();
            for (int pos = 0; pos < prompt_size; pos += chunk_size) {
                eval(pos, chunk_size, false);
                host_logits(chunk_size - 1);
            }
            kv_at(prompt_size - 1);
            std::cerr << "context-prefix-ns " << ns(before, Clock::now()) << '\n';
            std::ofstream captures(out / "logits.csv");
            captures.exceptions(std::ios::failbit | std::ios::badbit);
            captures << "position,input_token,vocab,top1_id,top1_logit,file\n";
            save_logits(out,captures,prompt_size-1,ids[prompt_size-1],output.data());
            std::cout << "ready" << std::endl;
            std::string request;
            while (std::getline(std::cin,request) && request != "quit") {
                require(request=="capture" || request=="warm" || request=="bench", "invalid context request");
                require(llama_memory_seq_rm(llama_get_memory(ctx.get()),0,prompt_size,-1),"could not remove decoded suffix");
                kv_at(prompt_size-1);
                std::array<int64_t, decode_steps> step_ns{};
                const auto all = Clock::now();
                for (int i=0; i<decode_steps; i++) {
                    const auto start=Clock::now();
                    int pos=prompt_size+i;
                    eval(pos,1,false);
                    host_logits(0);
                    step_ns[i]=ns(start,Clock::now());
                    if (request=="capture" && (i==0 || i==63 || i==64 || i==127)) {
                        save_logits(out,captures,pos,ids[pos],output.data());
                    }
                }
                auto elapsed=ns(all,Clock::now());
                captures.flush();
                kv_at(prompt_size+decode_steps-1);
                std::cout << "result " << request << ' ' << elapsed;
                for (auto n:step_ns) std::cout << ' ' << n;
                std::cout << std::endl;
            }
            llama_batch_free(batch);
            return;
        }
        std::cout << "ready" << std::endl;
        std::string cmd;
        while (std::getline(std::cin, cmd) && cmd != "quit") {
            if (cmd == "first") {
                reset();
                const auto start = Clock::now();
                eval(0, 1, false);
                host_logits(0);
                const auto end = Clock::now();
                kv_at(0);
                std::cout << "result first " << ns(start, end) << std::endl;
                continue;
            }
            require(cmd == "bench" || cmd == "warm", "expected first, bench, warm or quit");
            reset();
            const auto pp_start = Clock::now();
            eval(0, chunk_size, false);
            host_logits(chunk_size - 1);
            const auto pp_end = Clock::now();
            kv_at(chunk_size - 1);
            reset();
            for (int pos = 0; pos < prompt_size; pos += chunk_size) eval(pos, chunk_size, false);
            kv_at(prompt_size - 1);
            std::array<int64_t, decode_steps> step_ns{};
            const auto decode_start = Clock::now();
            for (int i = 0; i < decode_steps; ++i) {
                const auto start = Clock::now();
                eval(prompt_size + i, 1, false);
                host_logits(0);
                step_ns[i] = ns(start, Clock::now());
            }
            const auto decode_end = Clock::now();
            kv_at(prompt_size + decode_steps - 1);
            std::cout << "result " << cmd << ' ' << ns(pp_start, pp_end) << ' ' << ns(decode_start, decode_end);
            for (auto t : step_ns) std::cout << ' ' << t;
            std::cout << std::endl;
        }
    }
    llama_batch_free(batch);
    ctx.reset();
    model.reset();
    llama_backend_free();
}

int main(int argc, char ** argv) {
    bool context = argc==6 && std::string(argv[1])=="context";
    if (context) {
        std::string depth(argv[5]);
        if (depth!="4096" && depth!="32768") return 2;
        prompt_size=std::stoi(depth);
    }
    if (!context && (argc != 5 || (std::string(argv[1]) != "capture" && std::string(argv[1]) != "bench"))) {
        std::cerr << "usage: capture {capture|bench} CHECKPOINT TOKENS.csv OUTPUT-DIRECTORY\n"; return 2;
    }
    try { run(argv[1], argv[2], argv[3], argv[4]); }
    catch (const std::exception & ex) { std::cerr << ex.what() << '\n'; return 1; }
}
