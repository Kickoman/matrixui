#pragma once

#include <string>

namespace Words {

struct QueryStatus {
    bool ok{true};
    std::string message;
};

}  // namespace Words
