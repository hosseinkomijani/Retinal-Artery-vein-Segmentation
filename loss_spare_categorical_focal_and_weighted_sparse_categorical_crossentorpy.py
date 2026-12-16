import tensorflow as tf

def loss_focal_plus_weighted_sparse_ce( num_classes,  class_weights=None, focal_weight=1.0,    ce_weight=1.0,
                                        gamma=2.0,    alpha=0.25,    epsilon=1e-7):
    """
    Combined focal loss (multi-class, sparse labels) and
    class-weighted sparse categorical cross-entropy.

    Assumes:
      - y_pred: (B, H, W, C) with softmax probabilities.
      - y_true: (B, H, W) or (B, H, W, 1) integer labels in [0, C-1].
    """

    if class_weights is None:
        class_weights_t = None
    else:
        class_weights_t = tf.constant(class_weights, dtype=tf.float32)

    def loss(y_true, y_pred):
        # y_true: sparse ints
        y_true_int = tf.cast(y_true, tf.int32)
        if tf.rank(y_true_int) == 4:  # (B,H,W,1) -> (B,H,W)
            y_true_int = tf.squeeze(y_true_int, axis=-1)

        # clip predictions
        y_pred_clipped = tf.clip_by_value(y_pred, epsilon, 1. - epsilon)

        # ---------------- Weighted sparse CE ----------------
        ce_per_pixel = tf.keras.losses.sparse_categorical_crossentropy(
            y_true_int, y_pred_clipped, from_logits=False  )  # (B,H,W)

        if class_weights_t is not None:
            pixel_weights = tf.gather(class_weights_t, y_true_int)  # (B,H,W)
            ce_per_pixel = ce_per_pixel * pixel_weights

        ce_loss = tf.reduce_mean(ce_per_pixel)

        # ---------------- Focal term (sparse) ----------------
        # Gather p_t = p(y_true) per pixel: use one-hot or gather
        # One-hot for clarity:
        y_true_oh = tf.one_hot(y_true_int, depth=num_classes, dtype=y_pred_clipped.dtype)
        p_t = tf.reduce_sum(y_true_oh * y_pred_clipped, axis=-1)  # (B,H,W)

        # focal factor: alpha * (1 - p_t)^gamma
        focal_factor = alpha * tf.pow(1. - p_t, gamma)  # (B,H,W)

        focal_loss_per_pixel = focal_factor * ce_per_pixel  # reuse weighted CE here
        focal_loss = tf.reduce_mean(focal_loss_per_pixel)

        # ---------------- Combine ----------------
        total_loss = focal_weight * focal_loss + ce_weight * ce_loss
        return total_loss

    return loss

'''
how to use

from loss_spare_categorical_focal_and_weighted_sparse_categorical_crossentorpy import loss_focal_plus_weighted_sparse_ce

loss = loss_focal_plus_weighted_sparse_ce( num_classes=4, class_weights=[0.3 , 0.5 , 0.5, 0.7], focal_weight=1.0, ce_weight=1.0, gamma=1.3,  alpha=0.65)
'''

