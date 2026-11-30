"""use_cache option: the workflow's cache choice decides whether Gemini answers are reused.

reuse (default)  -> an existing cached answer is returned and no request is made.
fresh (use_cache=false) -> the cache is never consulted, a real request is made, and the new
                           answer is written back for later reuse.
The OSM/terrain cache (build.cached_json) is not affected by either mode.
"""
import os, unittest
from unittest import mock
import ai_agent as ai
import run_v2 as rv


class CacheModeTest(unittest.TestCase):
    def setUp(self):
        self.env=mock.patch.dict(os.environ,{},clear=False)
        self.env.start()
        os.environ.pop('NEWMAP_NO_AI_CACHE',None)
        os.environ['GEMINI_API_KEY']='test-key-for-cache-unit-tests'
        ai.ACTIVE_MODEL=None
        ai.MODEL_TRACE.clear()

    def tearDown(self):
        self.env.stop()

    def test_default_is_reuse(self):
        self.assertTrue(ai.ai_cache_enabled())
        self.assertEqual(rv.cache_mode(False),'reuse')

    def test_fresh_via_flag(self):
        self.assertEqual(rv.cache_mode(True),'fresh')
        self.assertFalse(ai.ai_cache_enabled())
        # A later run without the flag goes back to reuse; the env does not leak between runs.
        self.assertEqual(rv.cache_mode(False),'reuse')
        self.assertTrue(ai.ai_cache_enabled())

    def test_env_values(self):
        for value,fresh in (('1',True),('true',True),('YES',True),('on',True),('',False),('0',False),('false',False)):
            with self.subTest(value=value):
                os.environ['NEWMAP_NO_AI_CACHE']=value
                self.assertEqual(ai.ai_cache_enabled(),not fresh)

    def test_parser_flag(self):
        self.assertFalse(rv.parser().parse_args([]).no_ai_cache)
        self.assertTrue(rv.parser().parse_args(['--no-ai-cache']).no_ai_cache)

    def test_reuse_returns_cached_answer_without_request(self):
        cached={'approved':True,'quality':90,'issues':[],'actions':[]}
        with mock.patch.object(ai.b,'_read_cache',return_value=cached) as read, \
             mock.patch.object(ai.requests,'post',side_effect=AssertionError('no network in reuse cache hit')):
            self.assertEqual(ai.call('prompt'),cached)
        read.assert_called()
        self.assertTrue(ai.MODEL_TRACE[-1]['cached'])

    def test_fresh_skips_cache_and_calls_model(self):
        cached={'approved':True,'quality':90,'issues':[],'actions':[]}
        fresh={'approved':False,'quality':40,'issues':['x'],'actions':[]}
        response=mock.Mock(ok=True)
        response.json.return_value={'candidates':[{'content':{'parts':[{'text':'{"approved":false,"quality":40,"issues":["x"],"actions":[]}'}]}}]}
        written={}
        rv.cache_mode(True)
        with mock.patch.object(ai.b,'_read_cache',return_value=cached) as read, \
             mock.patch.object(ai.b,'_write_cache',side_effect=lambda p,d: written.update({str(p):d})), \
             mock.patch.object(ai.requests,'post',return_value=response) as post:
            result=ai.call('prompt')
        self.assertEqual(result,fresh)
        read.assert_not_called()
        post.assert_called_once()
        self.assertEqual(list(written.values()),[fresh])
        self.assertFalse(ai.MODEL_TRACE[-1]['cached'])

    def test_status_and_report_record_mode(self):
        import json, tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            rv.cache_mode(True); rv.progress(Path(d),'SEO','ai_review',1)
            status=json.loads((Path(d)/'run-status.json').read_text())
            self.assertEqual(status['ai_cache'],'fresh')
            rv.cache_mode(False); rv.progress(Path(d),'SEO','ai_review',1)
            status=json.loads((Path(d)/'run-status.json').read_text())
            self.assertEqual(status['ai_cache'],'reuse')


if __name__=='__main__':
    unittest.main()
