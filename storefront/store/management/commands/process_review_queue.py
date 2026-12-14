"""One serialized worker, automatically started after a review is committed."""
import time
from django.core.management.base import BaseCommand
from django.db import close_old_connections
from django.utils import timezone
from store.catalog import load_catalog
from store.models import Review
from store.review_analysis import lock_worker,process_batch,ROOT


class Command(BaseCommand):
    def add_arguments(self,parser):
        parser.add_argument('--watch',action='store_true')
        parser.add_argument('--idle-timeout',type=int,default=120)

    def handle(self,*args,**options):
        lock=lock_worker()
        if lock is None:return
        try:
            Review.objects.filter(analysis_status='processing').update(analysis_status='queued',analysis_updated_at=timezone.now())
            products={p['id']:p for p in load_catalog()['products']}
            idle_since=time.monotonic()
            while True:
                close_old_connections()
                reviews=list(Review.objects.filter(analysis_status='queued').order_by('created_at')[:8])
                if reviews:
                    idle_since=time.monotonic()
                    unknown=[r.pk for r in reviews if r.product_id not in products]
                    if unknown:
                        Review.objects.filter(pk__in=unknown).update(analysis_status='failed',analysis_error='Unknown product',analysis_updated_at=timezone.now())
                        continue
                    if (ROOT/'outputs/model57/session.lock').exists():
                        time.sleep(2);continue
                    process_batch(reviews,products)
                elif not options['watch'] or time.monotonic()-idle_since>=options['idle_timeout']:
                    return
                else:time.sleep(2)
        finally:lock.close()
