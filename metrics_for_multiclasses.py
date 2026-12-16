import tensorflow as tf
from tensorflow.keras import backend as K

def to_one_hot(y_true, num_classes):
    """
    Convert y_true to one-hot with shape [..., num_classes].
    Accepts:
      - integer labels with shape [...,] or [..., 1]
      - one-hot labels already with last dim == num_classes
    Works in both eager and graph mode safely.
    """
    y_true = tf.convert_to_tensor(y_true)
    shape = tf.shape(y_true)
    rank = tf.rank(y_true)

    # Ensure dtype is int32 for one_hot
    y_true = tf.cast(y_true, tf.int32)

    # If last dim equals num_classes, assume already one-hot
    if y_true.shape.rank is not None and y_true.shape[-1] == num_classes:
        return tf.cast(y_true, tf.float32)

    # If last dim == 1, squeeze it safely
    if y_true.shape.rank is not None and y_true.shape[-1] == 1:
        y_true = tf.squeeze(y_true, axis=-1)
    else:
        # dynamic check in case static shape is unknown
        y_true = tf.cond(
            tf.equal(tf.shape(y_true)[-1], 1),
            lambda: tf.squeeze(y_true, axis=-1),
            lambda: y_true, )

    # Now one-hot encode
    y_true = tf.one_hot(y_true, depth=num_classes, dtype=tf.float32)
    return y_true

# ------------------------------
# MeanIoU (exclude background)
# ------------------------------
class MeanIoU(tf.keras.metrics.Metric):
    def __init__(self, num_classes, name='mean_iou', **kwargs):
        super().__init__(name=name, **kwargs)
        self.num_classes = num_classes
        self._inner = tf.keras.metrics.MeanIoU(num_classes=num_classes)

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_true_o = to_one_hot(y_true, self.num_classes)
        y_true_idx = tf.argmax(y_true_o, axis=-1)
        y_pred_idx = tf.argmax(y_pred, axis=-1)
        self._inner.update_state(y_true_idx, y_pred_idx, sample_weight)

    def result(self):
        cm = tf.cast(self._inner.total_cm, tf.float32)
        sum_row = tf.reduce_sum(cm, axis=0)
        sum_col = tf.reduce_sum(cm, axis=1)
        tp = tf.linalg.tensor_diag_part(cm)
        denom = sum_row + sum_col - tp
        iou = tp / (denom + K.epsilon())
        #if self.num_classes > 1:
        #    iou = iou[1:]  # exclude background
        return tf.reduce_mean(iou)

    def reset_states(self):
        self._inner.reset_states()


# ------------------------------
# Dice (macro, exclude background)
# ------------------------------
class DiceScore(tf.keras.metrics.Metric):
    def __init__(self, num_classes=3, name='dice_score', **kwargs):
        super().__init__(name=name, **kwargs)
        self.num_classes = num_classes
        self.inter = self.add_weight(name='inter', shape=(num_classes,), initializer='zeros')
        self.union = self.add_weight(name='union', shape=(num_classes,), initializer='zeros')

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_true_o = to_one_hot(y_true, self.num_classes)
        y_pred_o = tf.one_hot(tf.argmax(y_pred, axis=-1), self.num_classes, dtype=tf.float32)

        y_true_f = tf.reshape(y_true_o, (-1, self.num_classes))
        y_pred_f = tf.reshape(y_pred_o, (-1, self.num_classes))

        inter = tf.reduce_sum(y_true_f * y_pred_f, axis=0)
        union = tf.reduce_sum(y_true_f, axis=0) + tf.reduce_sum(y_pred_f, axis=0)

        self.inter.assign_add(inter)
        self.union.assign_add(union)

    def result(self):
        dice = (2. * self.inter + K.epsilon()) / (self.union + K.epsilon())
        #if self.num_classes > 1:
        #    dice = dice[1:]
        return tf.reduce_mean(dice)

    def reset_states(self):
        self.inter.assign(tf.zeros_like(self.inter))
        self.union.assign(tf.zeros_like(self.union))


# Generic helper for tp/fp/fn/t n computations (works with integer or one-hot y_true)
def _prepare_preds_trues(y_true, y_pred, num_classes):
    y_true_o = to_one_hot(y_true, num_classes)
    y_pred_idx = tf.argmax(y_pred, axis=-1)
    y_pred_o = tf.one_hot(y_pred_idx, depth=num_classes, dtype=tf.float32)
    y_true_f = tf.reshape(y_true_o, (-1, num_classes))
    y_pred_f = tf.reshape(y_pred_o, (-1, num_classes))
    return y_true_f, y_pred_f


# ------------------------------
# Macro Precision
# ------------------------------
class MacroPrecision(tf.keras.metrics.Metric):
    def __init__(self, num_classes=3, name='macro_precision', **kwargs):
        super().__init__(name=name, **kwargs)
        self.num_classes = num_classes
        self.tp = self.add_weight(name='tp', shape=(num_classes,), initializer='zeros')
        self.fp = self.add_weight(name='fp', shape=(num_classes,), initializer='zeros')

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_true_f, y_pred_f = _prepare_preds_trues(y_true, y_pred, self.num_classes)
        tp = tf.reduce_sum(y_true_f * y_pred_f, axis=0)
        fp = tf.reduce_sum((1. - y_true_f) * y_pred_f, axis=0)
        self.tp.assign_add(tp)
        self.fp.assign_add(fp)

    def result(self):
        precision = self.tp / (self.tp + self.fp + K.epsilon())
        #if self.num_classes > 1:
        #    precision = precision[1:]
        return tf.reduce_mean(precision)

    def reset_states(self):
        self.tp.assign(tf.zeros_like(self.tp))
        self.fp.assign(tf.zeros_like(self.fp))


# ------------------------------
# Macro Recall
# ------------------------------
class MacroRecall(tf.keras.metrics.Metric):
    def __init__(self, num_classes=3, name='macro_recall', **kwargs):
        super().__init__(name=name, **kwargs)
        self.num_classes = num_classes
        self.tp = self.add_weight(name='tp', shape=(num_classes,), initializer='zeros')
        self.fn = self.add_weight(name='fn', shape=(num_classes,), initializer='zeros')

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_true_f, y_pred_f = _prepare_preds_trues(y_true, y_pred, self.num_classes)
        tp = tf.reduce_sum(y_true_f * y_pred_f, axis=0)
        fn = tf.reduce_sum(y_true_f * (1. - y_pred_f), axis=0)
        self.tp.assign_add(tp)
        self.fn.assign_add(fn)

    def result(self):
        recall = self.tp / (self.tp + self.fn + K.epsilon())
        #if self.num_classes > 1:
        #    recall = recall[1:]
        return tf.reduce_mean(recall)

    def reset_states(self):
        self.tp.assign(tf.zeros_like(self.tp))
        self.fn.assign(tf.zeros_like(self.fn))


# ------------------------------
# Macro F1
# ------------------------------
class MacroF1(tf.keras.metrics.Metric):
    def __init__(self, num_classes=3, name='macro_f1', **kwargs):
        super().__init__(name=name, **kwargs)
        self.num_classes = num_classes
        self.tp = self.add_weight(name='tp', shape=(num_classes,), initializer='zeros')
        self.fp = self.add_weight(name='fp', shape=(num_classes,), initializer='zeros')
        self.fn = self.add_weight(name='fn', shape=(num_classes,), initializer='zeros')

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_true_f, y_pred_f = _prepare_preds_trues(y_true, y_pred, self.num_classes)
        tp = tf.reduce_sum(y_true_f * y_pred_f, axis=0)
        fp = tf.reduce_sum((1. - y_true_f) * y_pred_f, axis=0)
        fn = tf.reduce_sum(y_true_f * (1. - y_pred_f), axis=0)
        self.tp.assign_add(tp)
        self.fp.assign_add(fp)
        self.fn.assign_add(fn)

    def result(self):
        prec = self.tp / (self.tp + self.fp + K.epsilon())
        rec = self.tp / (self.tp + self.fn + K.epsilon())
        f1 = 2.0 * prec * rec / (prec + rec + K.epsilon())
        #if self.num_classes > 1:
        #    f1 = f1[1:]
        return tf.reduce_mean(f1)

    def reset_states(self):
        self.tp.assign(tf.zeros_like(self.tp))
        self.fp.assign(tf.zeros_like(self.fp))
        self.fn.assign(tf.zeros_like(self.fn))


# ------------------------------
# Macro Specificity
# ------------------------------
class MacroSpecificity(tf.keras.metrics.Metric):
    def __init__(self, num_classes=3, name='macro_specificity', **kwargs):
        super().__init__(name=name, **kwargs)
        self.num_classes = num_classes
        self.tn = self.add_weight(name='tn', shape=(num_classes,), initializer='zeros')
        self.fp = self.add_weight(name='fp', shape=(num_classes,), initializer='zeros')

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_true_f, y_pred_f = _prepare_preds_trues(y_true, y_pred, self.num_classes)
        tn = tf.reduce_sum((1. - y_true_f) * (1. - y_pred_f), axis=0)
        fp = tf.reduce_sum((1. - y_true_f) * y_pred_f, axis=0)
        self.tn.assign_add(tn)
        self.fp.assign_add(fp)

    def result(self):
        spec = self.tn / (self.tn + self.fp + K.epsilon())
        #if self.num_classes > 1:
        #    spec = spec[1:]
        return tf.reduce_mean(spec)

    def reset_states(self):
        self.tn.assign(tf.zeros_like(self.tn))
        self.fp.assign(tf.zeros_like(self.fp))


# ------------------------------
# Macro AUC (one AUC per class, exclude background)
# ------------------------------
class MacroAUC(tf.keras.metrics.Metric):
    def __init__(self, num_classes=3, name='macro_auc', **kwargs):
        super().__init__(name=name, **kwargs)
        self.num_classes = num_classes
        self.auc_list = [tf.keras.metrics.AUC(name=f'auc_{i}') for i in range(num_classes)]

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_true_o = to_one_hot(y_true, self.num_classes)
        for i, auc_metric in enumerate(self.auc_list):
            y_true_c = tf.reshape(y_true_o[..., i], [-1])
            y_pred_c = tf.reshape(y_pred[..., i], [-1])
            sw = None
            if sample_weight is not None:
                try:
                    sw = tf.reshape(sample_weight, [-1])
                except Exception:
                    sw = None
            auc_metric.update_state(y_true_c, y_pred_c, sample_weight=sw)

    def result(self):
        vals = [auc.result() for auc in self.auc_list]
        vals = tf.stack(vals)
        #if self.num_classes > 1:
        #    vals = vals[1:]
        return tf.reduce_mean(vals)

    def reset_states(self):
        for auc_metric in self.auc_list:
            auc_metric.reset_states()



'''
from metrics_for_multiclasses import *

num_classes= 4 # including background bayad bashe

metrics = [ tf.keras.metrics.CategoricalAccuracy(name="accuracy"),
    MeanIoU(num_classes=num_classes),  DiceScore(num_classes=num_classes),
    MacroPrecision(num_classes=num_classes),  MacroRecall(num_classes=num_classes),
    MacroF1(num_classes=num_classes), MacroSpecificity(num_classes=num_classes),
    MacroAUC(num_classes=num_classes)]

'''