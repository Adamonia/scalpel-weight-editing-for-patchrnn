"""Offline sessions (the default): the operating system cuts off the internet, not a rule in the prompt.

'scalpel run' starts a program (for example an agent) in its own Linux network namespace. This namespace has no
network card. The program, its tools and all programs that it starts thus have no internet. The only way out is a
relay to the hosts of --allow-host (an agent needs the host of its own API).

A search that runs on the servers of the provider goes through the API, so the namespace cannot stop it.
For Claude Code, 'scalpel run' therefore also allows only its local tools (shell and files) and no MCP servers.
"""
import ctypes
import os
import select
import socket
import struct
import subprocess
import sys
import tempfile
import threading
from urllib.parse import urlparse

try:
    from .errors import ScalpelError
except ImportError:                 # run() starts this file as a program, without torch and the rest of the package
    from errors import ScalpelError

CLONE_NEWNET, CLONE_NEWUSER, CLONE_NEWNS = 0x40000000, 0x10000000, 0x20000
MS_BIND = 0x1000
SIOCSIFFLAGS, IFF_UP = 0x8914, 0x1
PROXY_VARS = ('http_proxy', 'https_proxy', 'all_proxy', 'no_proxy')
OFFLINE_ERROR = ("This session is offline (default), but this program has internet access. Start the agent with "
                 "'scalpel run' (Linux or WSL2), or create the session with 'scalpel init --online'.")
# Ways out that are not a network: Windows programs started from WSL, and containers.
SIDE_DOORS = ('/run/WSL', '/run/docker.sock')
# Agents with tools on the servers of the provider (web search, remote sessions): arguments that keep only local tools.
NO_WEB_ARGS = {'claude': ['--strict-mcp-config', '--tools', 'Bash,Read,Write,Edit,Glob,Grep']}


def is_offline():
    """True if this process has no network route except the loopback."""
    try:
        with open('/proc/net/route') as fp:
            if len(fp.readlines()) > 1:                         # the first line is the header
                return False
        with open('/proc/net/ipv6_route') as fp:
            return all(line.split()[-1] == 'lo' for line in fp)
    except FileNotFoundError:
        return not os.path.exists('/proc/net/ipv6_route') and os.path.exists('/proc/net/route')


def _cut_network():
    """Move this process to a new network namespace and switch on the loopback. Call it before any thread starts."""
    import fcntl                                                # not available on Windows
    uid, gid = os.getuid(), os.getgid()
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.unshare(CLONE_NEWUSER | CLONE_NEWNET | CLONE_NEWNS) != 0:
        raise ScalpelError('The network cannot be cut off here (%s). The system must allow user namespaces.'
                           % os.strerror(ctypes.get_errno()))
    for name, text in (('setgroups', 'deny'), ('uid_map', '%d %d 1' % (uid, uid)), ('gid_map', '%d %d 1' % (gid, gid))):
        with open('/proc/self/' + name, 'w') as fp:
            fp.write(text)
    for p in filter(os.path.exists, SIDE_DOORS):                # hidden only for this program and its children
        p = p.encode()
        if os.path.isdir(p):
            bad = libc.mount(b'tmpfs', p, b'tmpfs', ctypes.c_ulong(0), None)
        else:
            bad = libc.mount(b'/dev/null', p, None, ctypes.c_ulong(MS_BIND), None)
        if bad:
            raise ScalpelError('%s cannot be closed (%s).' % (p.decode(), os.strerror(ctypes.get_errno())))
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        fcntl.ioctl(s, SIOCSIFFLAGS, struct.pack('16sH14s', b'lo', IFF_UP, b''))
    if not is_offline():
        raise ScalpelError('The network was not cut off.')


def _pump(a, b):
    """Copy bytes in both directions until one side closes."""
    with a, b:
        while True:
            for r in select.select([a, b], [], [])[0]:
                data = r.recv(65536)
                if not data:
                    return
                (b if r is a else a).sendall(data)


def _serve(listener, handle):
    def quiet(conn):
        try:
            handle(conn)
        except OSError:
            conn.close()

    def loop():
        while True:
            threading.Thread(target=quiet, args=(listener.accept()[0],), daemon=True).start()
    threading.Thread(target=loop, daemon=True).start()


def _head(conn):
    data = b''
    while b'\r\n\r\n' not in data and len(data) < 65536:
        part = conn.recv(1)                                     # one byte: nothing after the head is read
        if not part:
            break
        data += part
    return data


def _open(host, port, proxy):
    """Connection to host:port, through the proxy of this computer if it has one."""
    if not proxy or host in ('localhost', '127.0.0.1'):
        return socket.create_connection((host, port), 30)
    p = urlparse(proxy)
    out = socket.create_connection((p.hostname, p.port), 30)
    out.sendall(b'CONNECT %s:%d HTTP/1.1\r\nHost: %s:%d\r\n\r\n' % (host.encode(), port, host.encode(), port))
    if b' 200' not in _head(out).split(b'\r\n')[0]:
        out.close()
        raise OSError('proxy refused %s' % host)
    return out


def _relay(allow, blocked):
    """Handler outside the namespace: opens a tunnel to an allowed host and refuses all others."""
    proxy = os.environ.get('HTTPS_PROXY') or os.environ.get('https_proxy')

    def handle(conn):
        words = _head(conn).split(b'\r\n')[0].decode('latin-1').split()
        host, _, port = (words[1] if len(words) > 1 else '').rpartition(':')
        if not words or words[0] != 'CONNECT' or (host.lower(), port) not in allow:
            blocked.append(words[1] if len(words) > 1 else '?')
            conn.sendall(b'HTTP/1.1 403 Forbidden\r\n\r\n')
            conn.close()
            return
        out = _open(host, int(port), proxy)
        out.settimeout(None)
        conn.sendall(b'HTTP/1.1 200 OK\r\n\r\n')
        _pump(conn, out)
    return handle


def run(cmd, allow_hosts=()):
    """Run a command without internet. Returns {'returncode', 'blocked'}; blocked lists the refused hosts."""
    if not sys.platform.startswith('linux'):
        raise ScalpelError('scalpel run needs Linux. On Windows use WSL2 or a Linux container.')
    allow = {(h.rpartition(':')[0], h.rpartition(':')[2]) if ':' in h else (h, '443')
             for h in (x.lower() for x in allow_hosts)}
    cmd, blocked = list(cmd) + NO_WEB_ARGS.get(os.path.basename(cmd[0]), []), []
    with tempfile.TemporaryDirectory(prefix='scalpel_') as d:
        path = os.path.join(d, 'relay')
        with socket.socket(socket.AF_UNIX) as listener:
            if allow:
                listener.bind(path)
                listener.listen(64)
                _serve(listener, _relay(allow, blocked))
            code = subprocess.run([sys.executable, os.path.abspath(__file__), path if allow else '-'] + cmd).returncode
    return {'returncode': code, 'blocked': sorted(set(blocked))}


def _inside(path, cmd):
    """Runs in the new namespace: local proxy to the relay, then the command."""
    _cut_network()
    env = {k: v for k, v in os.environ.items() if k.lower() not in PROXY_VARS}
    if path != '-':
        listener = socket.create_server(('127.0.0.1', 0))

        def handle(conn):
            out = socket.socket(socket.AF_UNIX)
            out.connect(path)
            _pump(conn, out)
        _serve(listener, handle)
        url = 'http://127.0.0.1:%d' % listener.getsockname()[1]
        env.update(HTTPS_PROXY=url, HTTP_PROXY=url, https_proxy=url, http_proxy=url)
    return subprocess.run(cmd, env=env).returncode


if __name__ == '__main__':
    try:
        sys.exit(_inside(sys.argv[1], sys.argv[2:]))
    except (ScalpelError, OSError) as exc:
        print('scalpel run: %s' % exc, file=sys.stderr)
        sys.exit(125)
