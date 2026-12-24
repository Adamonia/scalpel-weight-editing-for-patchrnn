#!/bin/sh
# newtry.sh ID REP SEED
mkdir -p /home/claude/tries/$1; cat > /home/claude/tries/$1/tool <<'P'
#!/usr/bin/env python3
import sys,socket,json,os
s=socket.socket(socket.AF_UNIX);s.connect(os.path.join(os.path.dirname(os.path.abspath(__file__)),'.sock'));s.sendall(json.dumps(sys.argv[1:]).encode()+b'\0')
d=b''
while True:
    x=s.recv(65536)
    if not x: break
    d+=x
print(d.decode())
P
chmod +x /home/claude/tries/$1/tool; nohup python3 /home/claude/exp/e4/serve.py $1 $2 $3 $4 > /home/claude/exp/e4/srv_$1.log 2>&1 &
