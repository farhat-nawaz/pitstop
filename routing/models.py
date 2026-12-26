"""Database models for fuel stations and local US places/ZIP lookup."""

from django.db import models

from routing.constants import normalize_place_name


class FuelStation(models.Model):
    """Deduplicated US fuel station with geocoded coordinates and retail price."""

    class GeocodeSource(models.TextChoices):
        US_PLACE = "us_place", "US Place Centroid"
        PHOTON = "photon", "Photon Geocoder"
        CSV = "csv", "Provided CSV"

    opis_id = models.PositiveIntegerField(unique=True)
    name = models.CharField(max_length=255)
    address = models.CharField(max_length=255)
    city = models.CharField(max_length=120)
    state = models.CharField(max_length=2)
    rack_id = models.PositiveIntegerField()
    retail_price = models.DecimalField(max_digits=12, decimal_places=8)
    latitude = models.FloatField()
    longitude = models.FloatField()
    geocode_source = models.CharField(
        max_length=32,
        choices=GeocodeSource.choices,
        default=GeocodeSource.US_PLACE,
    )

    class Meta:
        ordering = ["opis_id"]
        indexes = [
            models.Index(fields=["state", "city"], name="station_state_city_idx"),
            models.Index(fields=["latitude", "longitude"], name="station_lat_lon_idx"),
            models.Index(fields=["retail_price"], name="station_price_idx"),
        ]

    def __str__(self) -> str:
        return f"{self.name} ({self.city}, {self.state}) - ${self.retail_price:.3f}"


class USPlace(models.Model):
    """Offline US cities/towns and 5-digit ZIP codes for zero-HTTP-call geocoding."""

    class PlaceType(models.TextChoices):
        CITY = "city", "City / Town"
        ZIP = "zip", "ZIP Code"

    name = models.CharField(max_length=150)
    normalized_name = models.CharField(max_length=150)
    compact_name = models.CharField(max_length=150)
    state = models.CharField(max_length=2)
    postal_code = models.CharField(max_length=10, blank=True, default="")
    place_type = models.CharField(
        max_length=10,
        choices=PlaceType.choices,
        default=PlaceType.CITY,
    )
    latitude = models.FloatField()
    longitude = models.FloatField()

    class Meta:
        ordering = ["state", "name", "postal_code"]
        indexes = [
            models.Index(fields=["normalized_name", "state"], name="usplace_norm_state_idx"),
            models.Index(fields=["compact_name", "state"], name="usplace_compact_state_idx"),
            models.Index(fields=["postal_code"], name="usplace_postal_idx"),
        ]

    def save(self, *args, **kwargs) -> None:
        if not self.normalized_name:
            self.normalized_name = normalize_place_name(self.name)
        if not self.compact_name:
            self.compact_name = self.normalized_name.replace(" ", "")
        self.state = self.state.strip().upper()
        super().save(*args, **kwargs)

    def __str__(self) -> str:
        if self.postal_code:
            return f"{self.postal_code} ({self.name}, {self.state})"
        return f"{self.name}, {self.state}"
