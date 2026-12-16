import tensorflow as tf

def loss_dice_plus_weighted_sparse_ce(num_classes, class_weights=None, dice_weight=1.0, ce_weight=1.0, epsilon=1e-7):

    if class_weights is None:
        class_weights_t = None
    else:
        class_weights_t = tf.constant(class_weights, dtype=tf.float32)

    def loss(y_true, y_pred):
        # y_true: (B,H,W) or (B,H,W,1) integer labels
        # y_pred: (B,H,W,C) softmax probabilities

        # Ensure proper dtype and shape for labels
        y_true_int = tf.cast(y_true, tf.int32)
        if tf.rank(y_true_int) == 4:  # (B,H,W,1) -> (B,H,W)
            y_true_int = tf.squeeze(y_true_int, axis=-1)

        # Clip predictions for stability
        y_pred_clipped = tf.clip_by_value(y_pred, epsilon, 1. - epsilon)

        # -------- Weighted sparse categorical cross-entropy --------
        # Base sparse CCE (per-pixel, unreduced)
        ce_per_pixel = tf.keras.losses.sparse_categorical_crossentropy(
            y_true_int, y_pred_clipped, from_logits=False)  # shape: (B,H,W)

        if class_weights_t is not None:
            # Gather weight for each pixel's true class
            pixel_weights = tf.gather(class_weights_t, y_true_int)  # (B,H,W)
            ce_per_pixel = ce_per_pixel * pixel_weights

        ce_loss = tf.reduce_mean(ce_per_pixel)

        # -------- Multi-class Dice loss (via one-hot) --------
        # One-hot encode labels to shape (B,H,W,C)
        y_true_oh = tf.one_hot(y_true_int, depth=num_classes, dtype=y_pred_clipped.dtype)

        # Flatten over spatial dims: (B, H*W, C)
        y_true_flat = tf.reshape(y_true_oh, [tf.shape(y_true_oh)[0], -1, num_classes])
        y_pred_flat = tf.reshape(y_pred_clipped, [tf.shape(y_pred_clipped)[0], -1, num_classes])

        # Per-class Dice (per batch)
        intersection = tf.reduce_sum(y_true_flat * y_pred_flat, axis=1)  # (B,C)
        denom = ( tf.reduce_sum(y_true_flat, axis=1) + tf.reduce_sum(y_pred_flat, axis=1))  # (B,C)

        dice_per_class = (2.0 * intersection + epsilon) / (denom + epsilon)  # (B,C)

        # Optionally include class_weights here as well
        if class_weights_t is not None:
            dice_per_class = dice_per_class * class_weights_t

        # Average over classes and batch, then convert to loss
        dice_coeff = tf.reduce_mean(dice_per_class)
        dice_loss = 1.0 - dice_coeff

        # -------- Combine --------
        total_loss = dice_weight * dice_loss + ce_weight * ce_loss
        return total_loss

    return loss


'''
how to use

from loss_spare_categorical_dice_and_weighted_sparse_categorical_crossentorpy import loss_dice_plus_weighted_sparse_ce

loss= loss_dice_plus_weighted_sparse_ce(num_classes=4, class_weights=[0.1 , 0.5 , 0.5, 0.8], dice_weight=1.0, ce_weight=1.0)
'''
