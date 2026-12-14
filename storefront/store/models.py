import uuid
from django.db import models
from django.core.validators import MinValueValidator, MaxValueValidator


class Review(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    product_id = models.CharField(max_length=64, db_index=True)
    author_name = models.CharField(max_length=80)
    rating = models.PositiveSmallIntegerField(validators=[MinValueValidator(1), MaxValueValidator(5)])
    text = models.TextField(max_length=5000)
    created_at = models.DateTimeField(auto_now_add=True)
    analysis_status = models.CharField(max_length=16, default='queued', choices=[
        ('queued','Queued'),('processing','Analyzing'),('done','Analyzed'),('failed','Analysis failed')])
    analysis_result = models.JSONField(default=dict, blank=True)
    analysis_error = models.TextField(blank=True)
    analysis_updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ['-created_at', '-id']
        constraints = [models.CheckConstraint(condition=models.Q(rating__gte=1, rating__lte=5), name='review_rating_1_to_5')]


class Order(models.Model):
    """A local demonstration order; no payment information is collected."""
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    created_at = models.DateTimeField(auto_now_add=True)
    full_name = models.CharField(max_length=120)
    email = models.EmailField()
    address = models.CharField(max_length=240)
    city = models.CharField(max_length=100)
    postal_code = models.CharField(max_length=24)
    country = models.CharField(max_length=80)
    items = models.JSONField(default=list)
    subtotal = models.DecimalField(max_digits=10, decimal_places=2)
    shipping = models.DecimalField(max_digits=10, decimal_places=2)
    total = models.DecimalField(max_digits=10, decimal_places=2)
    status = models.CharField(max_length=30, default='demo_confirmed')
