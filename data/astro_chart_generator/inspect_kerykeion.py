from kerykeion import AstrologicalSubjectFactory
from kerykeion.chart_data_factory import ChartDataFactory

subject = AstrologicalSubjectFactory.from_birth_data("Test", 2000, 1, 1, 12, 0, lng=0, lat=0, tz_str="UTC", online=False)
chart_data = ChartDataFactory.create_natal_chart_data(subject)

print("Attributes of chart_data:", dir(chart_data))
print("Type of chart_data:", type(chart_data))

# Check for a dictionary or list
if hasattr(chart_data, 'planets_data'):
     print("planets_data type:", type(chart_data.planets_data))
     print("planets_data keys:", chart_data.planets_data.keys() if isinstance(chart_data.planets_data, dict) else "Not a dict")