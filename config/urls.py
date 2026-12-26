"""Root URL configuration for the Pitstop API."""

from django.contrib import admin
from django.urls import path

from routing.api import api

urlpatterns = [
    path("admin/", admin.site.urls),
    path("api/", api.urls),
]
