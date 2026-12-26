from django.contrib import admin

from routing.models import FuelStation, USPlace


@admin.register(FuelStation)
class FuelStationAdmin(admin.ModelAdmin):
    list_display = ("opis_id", "name", "city", "state", "retail_price", "geocode_source")
    list_filter = ("state", "geocode_source")
    search_fields = ("opis_id", "name", "city", "address")


@admin.register(USPlace)
class USPlaceAdmin(admin.ModelAdmin):
    list_display = ("name", "state", "postal_code", "place_type", "latitude", "longitude")
    list_filter = ("place_type", "state")
    search_fields = ("name", "postal_code")
