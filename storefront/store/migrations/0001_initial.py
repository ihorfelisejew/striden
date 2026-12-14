import uuid
from django.db import migrations, models


class Migration(migrations.Migration):
    initial = True
    dependencies = []
    operations = [migrations.CreateModel(name='Order', fields=[
        ('id', models.UUIDField(default=uuid.uuid4, editable=False, primary_key=True, serialize=False)),
        ('created_at', models.DateTimeField(auto_now_add=True)),
        ('full_name', models.CharField(max_length=120)), ('email', models.EmailField(max_length=254)),
        ('address', models.CharField(max_length=240)), ('city', models.CharField(max_length=100)),
        ('postal_code', models.CharField(max_length=24)), ('country', models.CharField(max_length=80)),
        ('items', models.JSONField(default=list)), ('subtotal', models.DecimalField(decimal_places=2,max_digits=10)),
        ('shipping', models.DecimalField(decimal_places=2,max_digits=10)),
        ('total', models.DecimalField(decimal_places=2,max_digits=10)),
        ('status', models.CharField(default='demo_confirmed',max_length=30)),
    ])]
