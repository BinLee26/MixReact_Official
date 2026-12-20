"""Choose online or EMA weights for offline inference."""


def select_raw_weights(model, weights):
    """Select weights on a loaded evaluation model, never on the training model."""
    if weights == 'online':
        # JointModel.predict_raw_clean selects raw only when raw_ema is absent.
        model.raw_ema = None
        model.use_raw_ema = False
    elif weights == 'ema':
        if model.raw_ema is None:
            raise ValueError('EMA evaluation requires EMA weights in the loaded model')
        model.use_raw_ema = True
    else:
        raise ValueError('Unknown raw weights: '+str(weights))
    return model
