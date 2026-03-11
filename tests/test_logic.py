def clean_transaction_amount(amount):
    """Dummy for cleaning data"""
    if amount < 0:
        return 0.0
    return float(amount)

def test_clean_transaction_amount():
    assert clean_transaction_amount(150.50) == 150.50
    assert clean_transaction_amount(-20.00) == 0.0
    print("Unit test passed!")
