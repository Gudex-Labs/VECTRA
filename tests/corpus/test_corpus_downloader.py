import unittest, tempfile, json, time
from pathlib import Path
from unittest.mock import patch
from scripts import build_natural as b

class DownloaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.cache=Path(self.tmp.name)
        for key,value in [('CACHE',self.cache),('MAX_WAIT',120),('LAST_REQUEST',None)]:
            p=patch.object(b,key,value); p.start(); self.addCleanup(p.stop)
    def test_retry_seconds(self):
        self.assertEqual(b.retry_seconds('180'),180)
        self.assertEqual(b.retry_seconds(None),300)
        self.assertEqual(b.retry_seconds('invalid'),300)
        self.assertEqual(b.retry_seconds('Wed, 01 Jan 2020 00:00:00 GMT'),0)
    def test_cache_after_success(self):
        data=json.dumps({'parse':{'title':'Test','revid':1,'text':'<p>Это достаточно длинный русский абзац для проверки загрузчика.</p>'}})
        with patch.object(b,'get',return_value=data) as call:
            self.assertEqual(b.wiki('Test'),b.wiki('Test')); self.assertEqual(call.call_count,1)
    def test_long_retry_persists_and_blocks(self):
        with patch.object(b,'request_once',side_effect=b.ResponseError(429,'900')) as req:
            with self.assertRaisesRegex(RuntimeError,'900 seconds'): b.get('test')
            self.assertEqual(req.call_count,1)
        self.assertGreater(json.loads(b.cooldown_path().read_text())['until'],time.time()+890)
        with patch.object(b,'via_curl') as curl, patch.object(b,'HTTP_CLIENT','curl'):
            with self.assertRaisesRegex(RuntimeError,'cooldown active'): b.request_once('test')
            curl.assert_not_called()
    def test_short_retry_waits(self):
        with patch.object(b,'HTTP_CLIENT','curl'), patch.object(b,'via_curl',side_effect=[b.ResponseError(503,'5'),'{}']) as req, patch.object(b.time,'sleep') as sleep:
            self.assertEqual(b.get('test'),'{}'); self.assertEqual(req.call_count,2)
            self.assertGreaterEqual(sleep.call_args_list[0].args[0],59)
            self.assertFalse(b.cooldown_path().exists())
    def test_invalid_prose_not_cached(self):
        with patch.object(b,'get',return_value='{"parse":{"text":"<p>123</p>"}}'):
            with self.assertRaisesRegex(RuntimeError,'No prose'): b.wiki('Test')
        self.assertFalse(list(self.cache.glob('*.json')))
    def test_curl_retry_header(self):
        from types import SimpleNamespace
        def fake_run(args, **kwargs):
            Path(args[args.index('--dump-header')+1]).write_bytes(b'HTTP/1.1 302 Found\r\nRetry-After: 1\r\n\r\nHTTP/2 429\r\nretry-after: 720\r\n\r\n')
            Path(args[args.index('--output')+1]).write_bytes(b'Rate limited')
            return SimpleNamespace(returncode=0,stdout=b'429',stderr=b'')
        with patch.object(b.shutil,'which',return_value='curl'),patch.object(b.subprocess,'run',side_effect=fake_run):
            with self.assertRaises(b.ResponseError) as err: b.via_curl('https://example.org')
            self.assertEqual(err.exception.status,429)
            self.assertEqual(err.exception.retry_after,'720')
    def test_api_limit(self):
        with patch.object(b,'request_once',return_value='{"error":{"code":"ratelimited"}}') as req:
            with self.assertRaisesRegex(RuntimeError,'300 seconds'): b.get('test')
            self.assertEqual(req.call_count,1)

if __name__=='__main__': unittest.main()
