from http.server import HTTPServer,BaseHTTPRequestHandler
import re,pathlib,time
class Handler(BaseHTTPRequestHandler):
 def do_POST(self):
  n=int(self.headers['Content-Length'])
  if not re.fullmatch('/[a-zA-Z0-9-]{1,64}',self.path) or n not in (7372800,3686400,2764800,230400):return self.send_error(400)
  data=self.rfile.read(n)
  assert len(data)==n
  with open('../images'+self.path,'xb') as f:f.write(data)
  self.send_response(200)
  self.send_header('Access-Control-Allow-Origin','*')
  self.end_headers()
server=HTTPServer(('127.0.0.1',53991),Handler)
server.timeout=240
while True:
 t=time.time()
 server.handle_request()
 if time.time()-t>=239:break
