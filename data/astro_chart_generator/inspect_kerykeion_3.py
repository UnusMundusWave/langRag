
from kerykeion import AstrologicalSubjectFactory
from kerykeion.chart_data_factory import ChartDataFactory

subject = AstrologicalSubjectFactory.from_birth_data("Test", 2000, 1, 1, 12, 0, lng=0, lat=0, tz_str="UTC", online=False)
# Ensure data is calculated (accessing a property might trigger it, or it's already there)
print("Attributes of subject:", dir(subject))

if hasattr(subject, 'sun'):
    print("Subject has sun:", subject.sun)
    print("Sun attributes:", dir(subject.sun))
    print("Sun sign:", subject.sun.sign)
    print("Sun house:", subject.sun.house)
