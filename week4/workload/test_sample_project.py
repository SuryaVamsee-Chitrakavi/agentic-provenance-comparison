from sample_project import calculate_total, calculate_discount, calculate_final_price

def test_total():
    assert calculate_total(100, 3) == 300

def test_discount():
    assert calculate_discount(300, 10) == 30

def test_final_price():
    assert calculate_final_price(100, 3, 10) == 270
