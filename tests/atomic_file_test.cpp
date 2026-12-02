#include "autograd/model_io.hpp"
#include "autograd/linear_classifier_io.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
std::string read(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    require(static_cast<bool>(input), "Unable to read fixture");
    return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}
struct Directory {
    std::filesystem::path path;
    Directory() {
        // Exclusive creation, never remove a pre-existing directory.
        const auto base = std::filesystem::temp_directory_path();
        for (unsigned i = 0; i < 1000; ++i) {
            auto candidate = base / ("autograd-atomic-link-test-" + std::to_string(i));
            if (std::filesystem::create_directory(candidate)) {
                path = candidate;
                return;
            }
        }
        throw std::runtime_error("No unused test directory");
    }
    ~Directory() { std::error_code error; std::filesystem::remove_all(path, error); }
};
template <class Save>
void check_collision(Save save, bool target_exists) {
    Directory directory;
    const auto checkpoint = directory.path / "checkpoint";
    const auto temporary = directory.path / "checkpoint.tmp";
    const auto target = directory.path / "foreign-data";
    { std::ofstream out(checkpoint); out << "published bytes\n"; }
    if (target_exists) { std::ofstream out(target); out << "foreign bytes\n"; }
    // A relative link exercises the real sibling directory resolution.
    std::filesystem::create_symlink(target.filename(), temporary);
    bool rejected = false;
    try { save(checkpoint); } catch (const std::runtime_error&) { rejected = true; }
    require(rejected, "Pre-existing temporary symlink accepted");
    require(read(checkpoint) == "published bytes\n", "Published checkpoint changed");
    require(std::filesystem::is_symlink(std::filesystem::symlink_status(temporary)),
            "Foreign temporary link was removed or replaced");
    require(std::filesystem::read_symlink(temporary) == target.filename(), "Link changed");
    if (target_exists) require(read(target) == "foreign bytes\n", "Foreign target changed");
    else require(!std::filesystem::exists(target), "Dangling target was created");
}
}

int main() {
    unsigned calls = 0;
    for (bool target_exists : {false, true}) {
        check_collision([&](const auto& p) {
            autograd::atomic_write_file(p, [&](std::ostream& out) { ++calls; out << "new"; });
        }, target_exists);
        require(calls == 0, "Writer called before collision rejection");
        const autograd::MLP mlp({2, 1}, 7);
        check_collision([&](const auto& p) { autograd::save_model_atomic(p, mlp); }, target_exists);
        const autograd::LinearClassifierModel classifier{1, 2, {1, 2, 3, 4}};
        check_collision([&](const auto& p) { autograd::save_linear_classifier_atomic(p, classifier); }, target_exists);
    }
    Directory directory;
    const auto checkpoint = directory.path / "checkpoint";
    autograd::atomic_write_file(checkpoint, [](std::ostream& out) { out << "first"; });
    autograd::atomic_write_file(checkpoint, [](std::ostream& out) { out << "second"; });
    require(read(checkpoint) == "second", "Ordinary overwrite failed");
    bool rejected = false;
    try {
        autograd::atomic_write_file(checkpoint, [](std::ostream& out) {
            out << "partial"; throw std::runtime_error("injected writer failure");
        });
    } catch (const std::runtime_error&) { rejected = true; }
    require(rejected && read(checkpoint) == "second", "Writer failure changed destination");
    require(!std::filesystem::exists(checkpoint.string()+".tmp"), "Owned temporary not cleaned");
    std::filesystem::create_directory(checkpoint.string()+".tmp");
    rejected = false;
    try { autograd::atomic_write_file(checkpoint, [](std::ostream&) {}); }
    catch (const std::runtime_error&) { rejected = true; }
    require(rejected && std::filesystem::is_directory(checkpoint.string()+".tmp"),
            "Temporary directory collision not preserved");
    std::cout << "PASS: six linked-temporary collisions, callback isolation, normal overwrite, "
                 "writer-failure cleanup and directory collision\n";
}
