#pragma once

#include "http_transport.h"

namespace fusionrt::http {

// Only these prebuilt, adjacent assets are served. No request path is
// interpreted as a filename, and no separate UI process owns model state.
struct Dashboard {
    Dashboard();
    bool available() const { return !html.empty(); }
    bool respond(std::string_view path, const Write& write) const;

private:
    std::string html, css, js;
};

// Negative: socket error, 0: timeout, 1: inference API, 2: local dashboard.
int incoming_listener(SocketHandle api, SocketHandle dashboard, int ms);

} // namespace fusionrt::http
