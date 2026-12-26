#include "cloudsllm/weights.hpp"
#include <ATen/ATen.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace cloudsllm {
namespace {
struct Mapping {
    void* data;
    std::size_t size;
    explicit Mapping(const std::filesystem::path& path) {
        int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        TORCH_CHECK(fd >= 0, "Cannot open ", path.filename().string());
        struct stat info{};
        if (fstat(fd, &info) != 0 || !S_ISREG(info.st_mode) || info.st_size < 8) {
            ::close(fd);
            throw std::runtime_error("Invalid shard");
        }
        size = info.st_size;
        data = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        TORCH_CHECK(data != MAP_FAILED, "mmap failed for ", path.filename().string());
    }
    Mapping(const Mapping&) = delete;
    Mapping& operator=(const Mapping&) = delete;
    ~Mapping() { munmap(data, size); }
};
struct View {
    std::shared_ptr<Mapping> file;
    std::size_t offset;
    at::ScalarType type;
    std::vector<int64_t> shape;
};
}

struct Weights::Index {
    std::unordered_map<std::string,View> items;
};

Weights::Weights(const std::string& directory, const std::string& index, int rank)
    : index_(std::make_shared<Index>()), rank_(rank) {
    TORCH_CHECK(rank >= 0 && rank < 8, "Expected local TP rank 0..7");
    std::unordered_map<std::string,std::shared_ptr<Mapping>> files;
    std::ifstream input(index);
    TORCH_CHECK(input, "Cannot open tensor index");
    index_->items.reserve(497172);
    std::string line, shard, key, dtype;
    while (std::getline(input,line)) {
        std::istringstream row(line);
        std::size_t start, length;
        TORCH_CHECK(row >> shard >> key >> dtype >> start >> length, "Bad index line");
        TORCH_CHECK(shard.find('/') == std::string::npos && shard.ends_with(".safetensors"),
                    "Invalid shard name");
        auto& file = files[shard];
        if (!file) file = std::make_shared<Mapping>(std::filesystem::path(directory) / shard);
        TORCH_CHECK(start >= 8 && start < file->size && length && length <= file->size - start,
                    "Out of bounds: ", key);
        auto type = dtype == "BF16" ? at::kBFloat16 : dtype == "U8" ? at::kByte : at::kFloat;
        TORCH_CHECK(type != at::kFloat || dtype == "F32", "Bad dtype: ",key);
        std::size_t bytes = c10::elementSize(type);
        TORCH_CHECK(start % bytes == 0, "Misaligned tensor: ", key);
        View v{file,start,type,{}};
        int64_t dim;
        while (row >> dim) {
            TORCH_CHECK(dim > 0 && v.shape.size() < 4 &&
                        static_cast<std::size_t>(dim) <= length / bytes, "Bad dimension: ",key);
            v.shape.push_back(dim);
            bytes *= dim;
        }
        TORCH_CHECK(row.eof() && !v.shape.empty() && bytes == length, "Shape mismatch: ",key);
        TORCH_CHECK(index_->items.emplace(key,std::move(v)).second, "Duplicate: ",key);
    }
    TORCH_CHECK(input.eof() && !index_->items.empty(), "Incomplete tensor index");
}

at::Tensor Weights::host(const std::string& name) const {
    auto it = index_->items.find(name);
    TORCH_CHECK(it != index_->items.end(),"Missing tensor: ",name);
    const auto& v = it->second;
    auto ptr = static_cast<char*>(v.file->data) + v.offset;
    return at::from_blob(ptr,v.shape,[keep=v.file](void*) {},at::TensorOptions().dtype(v.type));
}

at::Tensor Weights::get(const std::string& name, int dim, int parts, int part) const {
    auto t = host(name);
    if (dim != -1) {
        if (part == -1) part = rank_;
        TORCH_CHECK(dim >= 0 && dim < t.dim() && parts > 0 && part >= 0 && part < parts &&
                    t.size(dim) % parts == 0, "Invalid split: ",name);
        auto width = t.size(dim) / parts;
        t = t.narrow(dim, part * width, width);
    }
    return t.contiguous().to(at::Device(at::kCUDA, rank_));
}
} // namespace cloudsllm
