
from kerykeion import AstrologicalSubjectFactory
from kerykeion.chart_data_factory import ChartDataFactory

subject = AstrologicalSubjectFactory.from_birth_data("Test", 2000, 1, 1, 12, 0, lng=0, lat=0, tz_str="UTC", online=False)
chart_data = ChartDataFactory.create_natal_chart_data(subject)

if chart_data.aspects:
    print("First aspect:", chart_data.aspects[0])
    print("Type:", type(chart_data.aspects[0]))
    if isinstance(chart_data.aspects[0], dict):
        print("Keys:", chart_data.aspects[0].keys())
else:
    print("No aspects found.")
