"""Persistent review jobs and an isolated model subprocess; no GPU in Django."""
import json
import os
from pathlib import Path
import subprocess
import sys
from django.conf import settings
from django.utils import timezone
from .models import Review
from .aspect_aggregation import fingerprint

ROOT=Path(__file__).resolve().parents[2]
RUNTIME=ROOT/'outputs/site_worker'


def start_review_worker():
    if not getattr(settings,'ABSA_WORKER_AUTOSTART',True):return
    probe=lock_worker()
    if probe is None:return
    probe.close()
    RUNTIME.mkdir(parents=True,exist_ok=True)
    env=os.environ.copy()
    env['STOREFRONT_DATABASE_PATH']=str(settings.DATABASES['default']['NAME'])
    env['PYTHONIOENCODING']='utf-8'
    with (RUNTIME/'worker.log').open('a',encoding='utf-8') as log:
        try:
            subprocess.Popen([sys.executable,str(settings.BASE_DIR/'manage.py'),'process_review_queue','--watch'],
                cwd=str(ROOT),env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        except OSError as error:log.write('Worker launch failed: '+str(error)+'\n')


def lock_worker():
    RUNTIME.mkdir(parents=True,exist_ok=True)
    stream=None
    try:
        stream=(RUNTIME/'worker.lock').open('a+b')
        stream.seek(0,os.SEEK_END)
        if stream.tell()==0:stream.write(b'0');stream.flush()
        stream.seek(0)
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except OSError:
        if stream is not None:stream.close()
        return None
    return stream


def request_row(review,product):
    return dict(id='site-'+str(review.id),product_id=review.product_id,text=review.text,
                product_title=product.get('source_title') or product['name'],product_type=product['collection'])


def validate_result(row,result):
    if result['id']!=row['id'] or result['product_id']!=row['product_id'] or result['source_text']!=row['text']:
        raise ValueError('Result source mismatch')
    if result['source_sha256']!=fingerprint(row):raise ValueError('Result source hash mismatch')
    manifest=json.loads((ROOT/'models/model57/manifest.json').read_text(encoding='utf-8'))
    if result['model_sha256']!=manifest['adapter_files']['adapter_model.safetensors']:raise ValueError('Wrong model')
    if result['status']=='done':
        # The strict parser is pure Python; model libraries stay in the child.
        if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
        from absa.model57_contract import parse_output
        if parse_output(result['raw'],row)!=result['mentions']:raise ValueError('Parsed result mismatch')
    elif result['status']!='failed' or result['mentions']:
        raise ValueError('Unknown result status')
    return result


def process_batch(reviews,products):
    rows=[request_row(review,products[review.product_id]) for review in reviews]
    by_id={row['id']:(review,row) for review,row in zip(reviews,rows)}
    Review.objects.filter(pk__in=[r.pk for r in reviews]).update(analysis_status='processing',
        analysis_error='',analysis_updated_at=timezone.now())
    conda_python=Path.home()/'miniconda3/envs/krm_library/python.exe'
    python=os.environ.get('STOREFRONT_ANALYSIS_PYTHON') or (str(conda_python) if conda_python.is_file() else sys.executable)
    env=os.environ.copy();env['PYTHONIOENCODING']='utf-8'
    try:
        with (RUNTIME/'model.log').open('a',encoding='utf-8') as log:
            process=subprocess.Popen([python,'-u',str(ROOT/'scripts/analyze_website_reviews.py')],cwd=str(ROOT),
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,encoding='utf-8',env=env,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            process.stdin.write(json.dumps(rows,ensure_ascii=False));process.stdin.close()
            for line in process.stdout:
                if not line.startswith('ABSA_RESULT '):continue
                result=json.loads(line[len('ABSA_RESULT '):])
                review,row=by_id[result['id']]
                validate_result(row,result)
                Review.objects.filter(pk=review.pk,text=row['text'],analysis_status='processing').update(
                    analysis_status=result['status'],analysis_result=result,analysis_error=result.get('error',''),
                    analysis_updated_at=timezone.now())
            process.wait()
    except Exception as error:
        if 'process' in locals() and process.poll() is None:
            process.terminate();process.wait()
        Review.objects.filter(pk__in=[r.pk for r in reviews],analysis_status='processing').update(
            analysis_status='failed',analysis_error=str(error)[:1000],analysis_updated_at=timezone.now())
    finally:
        if 'process' in locals() and process.poll() is not None:
            lease=ROOT/'outputs/model57/session.lock'
            if lease.exists() and lease.read_text().strip()==str(process.pid):lease.unlink()
        Review.objects.filter(pk__in=[r.pk for r in reviews],analysis_status='processing').update(
            analysis_status='failed',analysis_error='Model process stopped without returning a result. See outputs/site_worker/model.log.',
            analysis_updated_at=timezone.now())
