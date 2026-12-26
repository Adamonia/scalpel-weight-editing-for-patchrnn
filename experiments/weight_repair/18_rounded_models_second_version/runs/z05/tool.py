import sys,socket,json,os
s=socket.create_connection(('127.0.0.1',int(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'.port')).read())));s.sendall(json.dumps(sys.argv[1:]).encode()+b'\0')
d=b''
while True:
    x=s.recv(65536)
    if not x: break
    d+=x
print(d.decode())
