#pragma once

#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <optional>

namespace Io {

std::optional<std::uint64_t> RegularFileSize(const std::filesystem::path& path);

// Stage beside the destination so publication can replace it in one rename.
class StagedOutput {
public:
    StagedOutput(const std::filesystem::path& output,
                 std::initializer_list<std::filesystem::path> inputs);
    ~StagedOutput();
    StagedOutput(const StagedOutput&) = delete;
    StagedOutput& operator=(const StagedOutput&) = delete;

    const std::filesystem::path& path() const { return stagedFile; }
    void publish() const;

private:
    std::filesystem::path destination;
    std::filesystem::path directory;
    std::filesystem::path stagedFile;
};

}  // namespace Io
