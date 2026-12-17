import unittest, tempfile, json, os
from unittest.mock import patch, MagicMock
from assistant import BASE,analyze,encode,validate,facts,narrative,online,render
from metrics import read_csv, contributions, find_shift
from pathlib import Path
import pandas as pd


class Checks(unittest.TestCase):
    def setUp(self):
        self.d=json.loads((BASE/'demo.json').read_text(encoding='utf-8'))
        self.ans=json.loads((BASE/'chatgpt.json').read_text(encoding='utf-8'))['answer']

    def test_funnel(self):
        self.assertEqual([self.d[g][m] for g in 'ab' for m in ('n','w1','trial','purchase','verified')],
                         [873,548,212,122,115,1081,175,102,32,32])

    def test_balance(self):
        a,b=self.d['a'],self.d['b']
        for k,metric in self.d['metrics'].items():
            for rows in metric['segments'].values():
                self.assertAlmostEqual(sum(r['pp'] for r in rows),100*(b[k]/b['n']-a[k]/a['n']))

    def test_ml(self):
        self.assertEqual(self.d['metrics']['purchase']['tree']['split'],'2026-05-25')
        self.assertEqual(self.d['metrics']['w1']['tree']['split'],'2026-06-01')

    def test_no_signal(self):
        df=pd.DataFrame(dict(reg=pd.date_range('2026-01-01',periods=120),purchase=False,complete=True))
        self.assertIsNone(find_shift(df,'purchase',pd.Timestamp('2026-07-01'))['split'])

    def test_no_trial(self):
        self.d['b']['trial']=0
        self.assertIn('немає бази',facts(self.d)['H3'])

    def test_bad_input(self):
        with tempfile.TemporaryDirectory() as folder:
            f=Path(folder)/'users.csv'
            for v in ['','unknown\nfoo','user_id,registration_date,country,platform,marketing_channel\n']:
                f.write_text(v)
                with self.assertRaises(ValueError):read_csv(f,'users')

    def test_bad_dates(self):
        with self.assertRaises(ValueError):
            analyze('.',bounds=['2026-01-02','2026-01-01','2026-04-01'])

    def test_wrong_metric(self):
        with self.assertRaises(ValueError):
            contributions(pd.DataFrame(),pd.DataFrame(),'country','profit')

    def test_reject_number(self):
        self.ans['summary']='Непідтверджена конверсія становить 88 %.'
        with self.assertRaises(ValueError):validate(self.ans)

    def test_reject_key(self):
        self.ans['hypotheses'][0]['id']='H7'
        with self.assertRaises(ValueError):validate(self.ans)

    def test_reject_cause(self):
        self.ans['hypotheses'][0]['idea']='Причиною є помилка в оплаті.'
        with self.assertRaises(ValueError):validate(self.ans)

    def test_cache(self):
        self.assertIn('ChatGPT',narrative(self.d)[1])
        self.d['a']['purchase']-=1
        self.assertEqual(narrative(self.d)[1],'Локальні правила')

    def test_html(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'out.html'
            self.d['audit']['distributions']['country']['</script><script>alert(42)']=2
            render(self.d,self.ans,'test',path,'purchase')
            self.assertNotIn('</script><script>alert(42)',path.read_text(encoding='utf-8'))

    def test_no_key(self):
        with patch.dict(os.environ,{'OPENAI_API_KEY':''}):
            with self.assertRaises(ValueError):online(facts(self.d),'example')

    def test_mock_api(self):
        with patch.dict(os.environ,{'OPENAI_API_KEY':'placeholder'}),patch('assistant.urlopen') as call:
            stream=call.return_value.__enter__.return_value
            stream.read.return_value=json.dumps(dict(status='completed',output=[dict(content=[
                dict(type='output_text',text=json.dumps(self.ans))])]))
            self.assertEqual(online(facts(self.d),'example'),self.ans)
            sent=json.loads(call.call_args.args[0].data)
            self.assertEqual(json.loads(sent['input']),facts(self.d))
            self.assertNotIn('user_id',sent['input'])
            stream.read.return_value='{"status":"incomplete"}'
            with self.assertRaises(ValueError):online(facts(self.d),'example')

    def test_from_csv(self):
        folder=BASE/'data'
        if not (folder/'users.csv').exists():
            self.skipTest('Три вихідні CSV є в повному ZIP')
        self.assertEqual(encode(analyze(folder)),encode(self.d))
        other=analyze(folder,bounds=['2026-05-01','2026-06-01','2026-07-01'])
        self.assertEqual([other[x]['purchase'] for x in 'ab'],[59,24])
        self.assertEqual(narrative(other)[1],'Локальні правила')
        with self.assertRaisesRegex(ValueError,'28'):
            analyze(folder,bounds=['2026-05-01','2026-07-25','2026-08-01'])


if __name__=='__main__':
    unittest.main()
