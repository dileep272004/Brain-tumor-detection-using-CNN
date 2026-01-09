from django.contrib import admin
from .models import Patient, Prediction

@admin.register(Patient)
class PatientAdmin(admin.ModelAdmin):
    list_display = ('name', 'age', 'gender', 'created_at')
    search_fields = ('name',)
    list_filter = ('gender', 'created_at')

@admin.register(Prediction)
class PredictionAdmin(admin.ModelAdmin):
    list_display = ('pk', 'patient', 'final_tumor', 'final_conf', 'timestamp')
    list_filter = ('final_tumor', 'timestamp')
    search_fields = ('patient__name',)
    readonly_fields = ('image', 'timestamp', 'final_tumor', 'final_conf')
    
    def has_add_permission(self, request):
        return False  # No manual adding — only through upload page