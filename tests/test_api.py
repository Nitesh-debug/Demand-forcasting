from app.api import health, model_info
def test_api_health():
    assert health()['status']=='ok'
def test_api_metadata():
    x=model_info(); assert x['horizon_days']==28 and x['store']=='CA_1'
