from services.attendance_store_csv import AttendanceStoreCSV

store = AttendanceStoreCSV(cooldown_seconds=0)  # disable cooldown for testing

action, row = store.record_scan("10023", 0.88)
print(action, row)

action, row = store.record_scan("10023", 0.91)
print(action, row)

action, row = store.record_scan("10023", 0.93)
print(action, row)