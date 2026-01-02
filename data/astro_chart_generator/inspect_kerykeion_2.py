
from kerykeion import AstrologicalSubjectFactory
from kerykeion.chart_data_factory import ChartDataFactory

subject = AstrologicalSubjectFactory.from_birth_data("Test", 2000, 1, 1, 12, 0, lng=0, lat=0, tz_str="UTC", online=False)
chart_data = ChartDataFactory.create_natal_chart_data(subject)

print("Type of active_points:", type(chart_data.active_points))
print("Content of active_points (first 2):", chart_data.active_points[:2] if isinstance(chart_data.active_points, list) else "Not a list")

if isinstance(chart_data.active_points, list) and len(chart_data.active_points) > 0:
    p = chart_data.active_points[0]
    print("First point attributes:", dir(p))
    print("First point name:", p.name)
    print("First point sign:", p.sign)
    print("First point house:", p.house)
    print("First point position:", p.position)
    print("First point retrograde:", p.retrograde)


print("Type of aspects:", type(chart_data.aspects))
print("Content of aspects (first 1):", chart_data.aspects[:1] if isinstance(chart_data.aspects, list) else "Not a list")
