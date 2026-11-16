"""HTTP service on explicit local IPv4 addresses and an optional Funnel origin."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import ipaddress
import logging
from pathlib import Path
import re
from urllib.parse import urlsplit, parse_qs

from engine import BusyError

WEB = Path(__file__).resolve().parent / 'web'


def normalize_public_origin(value):
    if not value:
        return None
    parts = urlsplit(value)
    if (parts.scheme != 'https' or not parts.hostname or parts.username or parts.password
            or parts.path or parts.query or parts.fragment
            or not re.fullmatch(r'[a-zA-Z0-9](?:[a-zA-Z0-9.-]*[a-zA-Z0-9])?', parts.hostname)):
        raise ValueError('Public origin must be one explicit HTTPS origin without a path')
    if parts.port is not None and not 1 <= parts.port <= 65535:
        raise ValueError('Invalid public HTTPS port')
    return 'https://' + parts.netloc.lower()


def normalize_listen_addresses(values):
    networks = [ipaddress.ip_network(value) for value in
                ('127.0.0.0/8', '10.0.0.0/8', '172.16.0.0/12', '192.168.0.0/16',
                 '100.64.0.0/10', '169.254.0.0/16')]
    result = []
    for value in values:
        address = ipaddress.ip_address('127.0.0.1' if value == 'localhost' else value)
        if address.version != 4 or not any(address in network for network in networks):
            raise ValueError('Listen addresses must be explicit loopback or private IPv4 addresses')
        if str(address) not in result:
            result.append(str(address))
    if not result:
        raise ValueError('At least one listen address is required')
    return result


def create_server(address, evaluator, public_origin=None, lan_addresses=()):
    bind_host = normalize_listen_addresses([address[0]])[0]
    if bind_host != '127.0.0.1' or public_origin or lan_addresses:
        raise ValueError('The local service only binds to 127.0.0.1')
    allowed_addresses = {'127.0.0.1'}
    address = (bind_host, address[1])
    public_origin = normalize_public_origin(public_origin)
    public_host = urlsplit(public_origin).netloc if public_origin else None

    class Handler(BaseHTTPRequestHandler):
        server_version = 'CheckpointEval/1.0'

        def log_message(self, fmt, *args):
            logging.info('%s %s', self.client_address[0], fmt % args)

        def reply(self, status, data, kind='application/json; charset=utf-8', extra=None):
            if not isinstance(data, bytes):
                data = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
            self.send_response(status)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('X-Frame-Options', 'DENY')
            self.send_header('Content-Security-Policy', "default-src 'self'; script-src 'self'; style-src 'self'; media-src 'self'; connect-src 'self'; frame-ancestors 'none'")
            for key, value in (extra or {}).items(): self.send_header(key, value)
            self.end_headers()
            try: self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError): pass

        def allowed_host(self):
            authority = self.headers.get('Host', '').lower()
            if public_host and authority == public_host:
                return True
            try:
                parts = urlsplit('http://' + authority)
                clean = not (parts.username or parts.password or parts.path or parts.query or parts.fragment)
                local = parts.hostname in ('127.0.0.1', 'localhost')
                lan = parts.hostname in allowed_addresses and parts.port == self.server.server_port
                if clean and (local or lan) and (parts.port is None or 1 <= parts.port <= 65535):
                    return True
            except ValueError:
                pass
            self.reply(403, {'error': '请使用 http://127.0.0.1 访问本地试听服务。'})
            return False

        def do_GET(self):
            if not self.allowed_host(): return
            path = urlsplit(self.path).path
            try:
                if path == '/api/health':
                    return self.reply(200, evaluator.health())
                if path == '/api/models':
                    experiment = parse_qs(urlsplit(self.path).query).get('experiment', [None])[0]
                    return self.reply(200, {'models': evaluator.catalog.models(experiment)})
                if path == '/api/experiments':
                    return self.reply(200, {'experiments': evaluator.catalog.list(),
                                           'default_experiment': evaluator.catalog.DEFAULT})
                if path == '/api/runs':
                    return self.reply(200, {'runs': evaluator.history()})
                match = re.fullmatch(r'/api/runs/([a-f0-9]{32})(/audio)?', path)
                if match:
                    folder = evaluator.run_path(match[1])
                    if match[2]:
                        return self.reply(200, (folder / 'audio.wav').read_bytes(), 'audio/wav',
                                          {'Content-Disposition': f'inline; filename="{match[1]}.wav"'})
                    return self.reply(200, (folder / 'result.json').read_bytes(), extra={
                        'Content-Disposition': f'attachment; filename="{match[1]}.json"'})
                static = {'/': ('index.html', 'text/html; charset=utf-8'),
                          '/app.js': ('app.js', 'text/javascript; charset=utf-8'),
                          '/style.css': ('style.css', 'text/css; charset=utf-8')}
                if path in static:
                    name, kind = static[path]
                    return self.reply(200, (WEB / name).read_bytes(), kind)
                return self.reply(404, {'error': '资源不存在。'})
            except FileNotFoundError:
                self.reply(404, {'error': '版本或试听记录不存在。'})
            except ValueError as error:
                self.reply(400, {'error': str(error)})
            except Exception:
                logging.exception('GET failed')
                self.reply(500, {'error': '读取失败，请查看服务日志。'})

        def do_POST(self):
            if not self.allowed_host(): return
            path = urlsplit(self.path).path
            if path not in ('/api/synthesize','/api/experiments','/api/compact'):
                return self.reply(404, {'error': '接口不存在。'})
            origin = self.headers.get('Origin')
            host = self.headers.get('Host', '').lower()
            allowed_origin = public_origin if public_host and host == public_host else 'http://' + host
            if origin and origin.lower() != allowed_origin:
                return self.reply(403, {'error': '不接受跨站请求。'})
            if path in ('/api/experiments','/api/compact') and not origin:
                return self.reply(403, {'error': '目录操作必须来自本机试听页面。'})
            if self.headers.get('Content-Type', '').split(';')[0].strip() != 'application/json':
                return self.reply(415, {'error': 'Content-Type 必须为 application/json。'})
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 8192:
                    return self.reply(413, {'error': '请求体须为 1–8192 bytes。'})
                self.connection.settimeout(15)
                payload = json.loads(self.rfile.read(size))
                if path == '/api/compact':
                    return self.reply(201, evaluator.compact(payload))
                if path == '/api/experiments':
                    if not isinstance(payload, dict):
                        raise ValueError('请求必须是 JSON 对象。')
                    for name in ('path','id','label','config','tokens'):
                        if name in payload and (not isinstance(payload[name],str) or not payload[name].strip()):
                            raise ValueError(f'{name} 必须为非空字符串。')
                    record = evaluator.catalog.register(payload.get('path'), payload.get('id'),
                        payload.get('label'), payload.get('config'), payload.get('tokens'))
                    return self.reply(201, {'experiment': record})
                return self.reply(201, evaluator.synthesize(payload))
            except BusyError as error:
                return self.reply(409, {'error': str(error)}, extra={'Retry-After': '3'})
            except FileExistsError as error:
                return self.reply(409, {'error': '输出目录已存在，未覆盖。请刷新列表或更换输出目录名。', 'detail':str(error)})
            except FileNotFoundError:
                return self.reply(404, {'error': '模型版本不存在，请刷新版本列表。'})
            except (ValueError, UnicodeDecodeError) as error:
                return self.reply(400, {'error': str(error)})
            except TimeoutError:
                return self.reply(408, {'error': '请求读取超时。'})
            except Exception:
                logging.exception('POST synthesis failed')
                return self.reply(500, {'error': '合成失败，请查看服务日志或尝试其他模型。'})

    server = ThreadingHTTPServer(address, Handler)
    server.daemon_threads = True
    return server
