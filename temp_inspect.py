import joblib
rf = joblib.load('models/random_forest_model.pkl')
print('Type:', type(rf))
print('Has calibrated_classifiers_:', hasattr(rf, 'calibrated_classifiers_'))
if hasattr(rf, 'calibrated_classifiers_'):
    print('Number of calibrated classifiers:', len(rf.calibrated_classifiers_))
    print('First estimator type:', type(rf.calibrated_classifiers_[0].estimator))
    print('Has feature_importances_:', hasattr(rf.calibrated_classifiers_[0].estimator, 'feature_importances_'))
    if hasattr(rf.calibrated_classifiers_[0].estimator, 'feature_importances_'):
        try:
            print('Shape:', rf.calibrated_classifiers_[0].estimator.feature_importances_.shape)
        except Exception as e:
            print('Error:', e)