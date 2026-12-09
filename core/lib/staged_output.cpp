#include "core/lib/staged_output.h"

#include "core/lib/file_stream.h"

#include <random>
#include <system_error>

namespace Io {
namespace fs = std::filesystem;

std::optional<std::uint64_t> RegularFileSize(const fs::path& path) {
    std::error_code error;
    if (!fs::is_regular_file(path, error)) {
        return std::nullopt;
    }
    const auto size = fs::file_size(path, error);
    return error ? std::nullopt : std::optional<std::uint64_t>(size);
}

namespace {

fs::file_status DestinationStatus(const fs::path& path) {
    std::error_code error;
    const auto status = fs::symlink_status(path, error);
    if (error && error != std::errc::no_such_file_or_directory) {
        throw Error("Can't check output path " + path.string() + ": " + error.message());
    }
    if (fs::exists(status) && !fs::is_regular_file(status)) {
        throw Error("Output must be a regular file: " + path.string());
    }
    return status;
}

}  // namespace

StagedOutput::StagedOutput(const fs::path& output, std::initializer_list<fs::path> inputs) {
    std::error_code error;
    destination = fs::weakly_canonical(output, error);
    if (error || output.empty()) {
        throw Error("Can't resolve output path: " + output.string());
    }
    if (fs::exists(DestinationStatus(destination))) {
        for (const auto& input : inputs) {
            if (!input.empty() && fs::equivalent(destination, input, error)) {
                throw Error("Output file is also an input: " + output.string());
            }
        }
    }

    std::random_device random;
    for (int attempt = 0; attempt < 32; ++attempt) {
        auto candidate = destination.parent_path() / (".words-" + std::to_string(random()));
        auto file = candidate / destination.filename();
        if (fs::create_directory(candidate, error)) {
            directory = std::move(candidate);
            stagedFile = std::move(file);
            return;
        }
        if (error && error != std::errc::file_exists) {
            throw Error("Can't stage output " + output.string() + ": " + error.message());
        }
    }
    throw Error("Can't reserve a staging directory for " + output.string());
}

StagedOutput::~StagedOutput() {
    std::error_code ignored;
    fs::remove(stagedFile, ignored);
    fs::remove(directory, ignored);
}

void StagedOutput::publish() const {
    std::error_code error;
    const auto status = DestinationStatus(destination);
    if (fs::exists(status)) {
        // Preserve the mode of an existing artifact when it is replaced.
        fs::permissions(stagedFile, status.permissions(), error);
        if (error) {
            throw Error("Can't preserve permissions for " + destination.string() + ": " + error.message());
        }
    }
    fs::rename(stagedFile, destination, error);
    if (error) {
        throw Error("Can't publish " + destination.string() + ": " + error.message());
    }
}

}  // namespace Io
