from django.apps import AppConfig


class RoutingConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "routing"

    def ready(self) -> None:
        # Ensure any stale in-memory spatial index is cleared on app re-initialization.
        from routing.services.spatial_index import reset_station_index

        reset_station_index()
