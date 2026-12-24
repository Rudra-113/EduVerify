# Barcode Attendance System

This version supports two kinds of values:
1. Existing ID-card barcode values stored in the `barcode` column.
2. Registration numbers stored in the `reg_no` column.

The scanner checks `barcode` first and then `reg_no`.

The included sample mapping is:
- Registration number: `2500540100155`
- Barcode value: `BBDITM/BT-CS/2025/00185`

Add more barcode values to the `barcode` column of `data/students.csv` as you receive/test them.

Run:
```bash
pip install -r requirements.txt
python app.py
```
Then open http://127.0.0.1:5000
