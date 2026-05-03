import http.server
import socketserver
import os
import webbrowser

PORT = 8080

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'frontend'))

Handler = http.server.SimpleHTTPRequestHandler

print("=" * 50)
print("  环境噪声污染监测系统 - 前端服务")
print("=" * 50)
print()
print(f"前端服务运行在: http://localhost:{PORT}")
print(f"请在浏览器中打开上述地址访问系统")
print()
print("按 Ctrl+C 停止服务")
print()

try:
    webbrowser.open(f"http://localhost:{PORT}")
except:
    pass

with socketserver.TCPServer(("", PORT), Handler) as httpd:
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n服务已停止")
