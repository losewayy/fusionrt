#include "dashboard.h"

#include <filesystem>
#include <fstream>
#include <iterator>
#ifdef _WIN32
#include <windows.h>
#endif

namespace fusionrt::http {
namespace {

std::filesystem::path executable_dir() {
#ifdef _WIN32
    std::wstring path(32768, L'\0');
    const DWORD n = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
    if (n == 0 || n >= path.size()) return {};
    path.resize(n);
    return std::filesystem::path(path).parent_path();
#else
    std::error_code error;
    auto exe = std::filesystem::read_symlink("/proc/self/exe", error);
    return error ? std::filesystem::path{} : exe.parent_path();
#endif
}

std::string load(const std::filesystem::path& path, const char* mime) {
    std::ifstream file(path, std::ios::binary);
    if (!file) return {};
    const std::string body{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
    if (body.empty() || file.bad()) return {};
    return std::string("HTTP/1.1 200 OK\r\nConnection: close\r\nCache-Control: no-store\r\n"
                       "X-Content-Type-Options: nosniff\r\n"
                       "Content-Security-Policy: default-src 'self'; font-src 'self' data:; "
                       "img-src 'self' data:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; "
                       "base-uri 'none'; form-action 'none'\r\nContent-Type: ") +
           mime + "; charset=utf-8\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
}

} // namespace

Dashboard::Dashboard() {
    const auto dir = executable_dir();
    if (dir.empty()) return;
    const auto assets = dir / "dashboard";
    html = load(assets / "dashboard.html", "text/html");
    if (html.empty()) return;
    css = load(assets / "dashboard.css", "text/css");
    js = load(assets / "dashboard.js", "text/javascript");
    if (css.empty() || js.empty()) html.clear();
}

bool Dashboard::respond(std::string_view path, const Write& write) const {
    if (!available()) return false;
    if (path == "/" || path == "/dashboard" || path == "/dashboard/") write(html);
    else if (path == "/dashboard.css") write(css);
    else if (path == "/dashboard.js") write(js);
    else return false;
    return true;
}

int incoming_listener(SocketHandle api, SocketHandle dashboard, int ms) {
    if (dashboard == invalid_socket) return socket_ready(api, false, ms);
#ifdef _WIN32
    fd_set reads;
    FD_ZERO(&reads);
    FD_SET(api, &reads);
    FD_SET(dashboard, &reads);
    timeval timeout{ms / 1000, (ms % 1000) * 1000};
    const auto result = select(0, &reads, nullptr, nullptr, &timeout);
    if (result <= 0) return result;
    return FD_ISSET(api, &reads) ? 1 : 2;
#else
    pollfd fds[]{{api, POLLIN, 0}, {dashboard, POLLIN, 0}};
    const int result = poll(fds, 2, ms);
    if (result <= 0) return result;
    return fds[0].revents ? 1 : 2;
#endif
}

} // namespace fusionrt::http
