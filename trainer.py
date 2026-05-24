import numpy as np
import torch
import tensorflow as tf
from tensorflow import keras
from .backbone import make_pt_optimizer
from .generators import normalize, BASE_AUG
from .saliency import compute_saliency_map, apply_soft_vig_blend
from config import SOFT_BLEND_ALPHA
import cv2


# ── helpers ───────────────────────────────────────────────────────────────────

def _raw_batch_standard(generator, step):
    idxs = generator.indices[step * generator.batch_size:(step + 1) * generator.batch_size]
    imgs, labels = [], []
    for i in idxs:
        fpath, label = generator.samples[i]
        img = cv2.imread(fpath)
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (generator.img_size, generator.img_size))
        if generator.augment:
            img = BASE_AUG(image=img)['image']
        imgs.append(normalize(img))
        labels.append(label)
    return (
        np.stack(imgs),
        keras.utils.to_categorical(labels, generator.num_classes),
    )


def _raw_batch_vig(generator, step):
    idxs = generator.indices[step * generator.batch_size:(step + 1) * generator.batch_size]
    imgs, labels, spatial = [], [], []
    for i in idxs:
        fpath, label = generator.samples[i]
        img = cv2.imread(fpath)
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (generator.img_size, generator.img_size))

        if fpath in generator.saliency_cache:
            cam = generator.saliency_cache[fpath]
        else:
            cam = compute_saliency_map(
                generator.backbone, normalize(img),
                generator.arch_key, generator.device)

        blended = apply_soft_vig_blend(img, cam, alpha=SOFT_BLEND_ALPHA)
        blended = BASE_AUG(image=blended)['image']
        imgs.append(normalize(blended))
        labels.append(label)

        cam_flat = cam.flatten()
        if len(cam_flat) < 49:
            cam_flat = np.pad(cam_flat, (0, 49 - len(cam_flat)))
        spatial.append(cam_flat[:49])

    return (
        np.stack(imgs),
        keras.utils.to_categorical(labels, generator.num_classes),
        np.stack(spatial).astype(np.float32),
    )


# ── training stages ───────────────────────────────────────────────────────────

def _default_callbacks(ckpt_keras, monitor='val_loss'):
    return [
        keras.callbacks.EarlyStopping(
            monitor=monitor, patience=5, restore_best_weights=True),
        keras.callbacks.ModelCheckpoint(
            ckpt_keras, save_best_only=True,
            monitor=monitor, save_weights_only=True),
        keras.callbacks.ReduceLROnPlateau(
            monitor=monitor, factor=0.5, patience=3, verbose=1),
    ]


def keras_fit_stage(classifier, backbone, train_gen, valid_gen,
                    loss_fn, class_weights_dict,
                    epochs: int, lr: float,
                    ckpt_keras: str, ckpt_pt: str, label: str):
    backbone.eval()
    classifier.compile(
        optimizer=keras.optimizers.Adam(lr),
        loss=loss_fn,
        metrics=['accuracy'])
    print(f"\n  [{label}] Keras .fit() | epochs={epochs} | LR={lr}")
    return classifier.fit(
        train_gen,
        validation_data=valid_gen,
        epochs=epochs,
        callbacks=_default_callbacks(ckpt_keras),
        class_weight=class_weights_dict)


def vig_stage1(classifier, backbone, vig_train_gen, valid_gen,
               loss_fn, class_weights_dict,
               epochs: int, lr: float,
               ckpt_keras: str, ckpt_pt: str, label: str):
    backbone.eval()
    keras_opt = keras.optimizers.Adam(lr)
    classifier.compile(optimizer=keras_opt, loss=loss_fn, metrics=['accuracy'])

    best_val, patience_ctr, patience = np.inf, 0, 5
    hist = {'loss': [], 'accuracy': [], 'val_loss': [], 'val_accuracy': []}

    for epoch in range(epochs):
        print(f"\n  [{label}] Epoch {epoch + 1}/{epochs}")
        t_loss, t_acc = [], []
        vig_train_gen.on_epoch_end()

        for step in range(len(vig_train_gen)):
            f_np, l_oh, s_np = vig_train_gen[step]
            feats_tf   = tf.Variable(f_np,  dtype=tf.float32)
            labels_tf  = tf.constant(l_oh,  dtype=tf.float32)
            spatial_tf = tf.constant(s_np,  dtype=tf.float32)

            with tf.GradientTape() as tape:
                preds    = classifier(feats_tf, training=True)
                loss_val = loss_fn(labels_tf, preds, feat_spatial=spatial_tf)

            grads = tape.gradient(loss_val, classifier.trainable_variables)
            keras_opt.apply_gradients(zip(grads, classifier.trainable_variables))
            del tape

            acc = np.mean(np.argmax(preds.numpy(), 1) == np.argmax(l_oh, 1))
            t_loss.append(float(loss_val))
            t_acc.append(acc)

        v_loss, v_acc = [], []
        for step in range(len(valid_gen)):
            f_np, l_oh = valid_gen[step]
            p  = classifier(tf.constant(f_np, dtype=tf.float32), training=False)
            vl = loss_fn(tf.constant(l_oh, dtype=tf.float32), p, feat_spatial=None)
            v_loss.append(float(vl))
            v_acc.append(np.mean(np.argmax(p.numpy(), 1) == np.argmax(l_oh, 1)))

        el, ea = np.mean(t_loss), np.mean(t_acc)
        vl, va = np.mean(v_loss), np.mean(v_acc)
        for k, v in zip(['loss','accuracy','val_loss','val_accuracy'], [el,ea,vl,va]):
            hist[k].append(v)
        print(f"    loss={el:.4f} acc={ea:.4f} | val_loss={vl:.4f} val_acc={va:.4f}")

        if vl < best_val:
            best_val, patience_ctr = vl, 0
            classifier.save_weights(ckpt_keras)
            torch.save(backbone.state_dict(), ckpt_pt)
            print("    ✓ Best saved")
        else:
            patience_ctr += 1
            if patience_ctr >= patience:
                print(f"    Early stopping at epoch {epoch + 1}")
                break

    return hist


def manual_stage(classifier, backbone, train_gen, valid_gen,
                 loss_fn, epochs: int, keras_lr: float, pt_lr: float,
                 ckpt_keras: str, ckpt_pt: str, label: str,
                 use_vig: bool = False, device: str = 'cuda'):
    backbone.train()
    keras_opt = keras.optimizers.Adam(keras_lr)
    classifier.compile(optimizer=keras_opt, loss=loss_fn, metrics=['accuracy'])
    pt_opt = make_pt_optimizer(backbone, pt_lr)

    best_val, patience_ctr, patience = np.inf, 0, 5
    hist = {'loss': [], 'accuracy': [], 'val_loss': [], 'val_accuracy': []}

    for epoch in range(epochs):
        print(f"\n  [{label}] Epoch {epoch + 1}/{epochs}")
        t_loss, t_acc = [], []
        train_gen.on_epoch_end()

        for step in range(len(train_gen)):
            if use_vig:
                imgs_np, labels_oh, spatial_np = _raw_batch_vig(train_gen, step)
                spatial_tf = tf.constant(spatial_np, dtype=tf.float32)
            else:
                imgs_np, labels_oh = _raw_batch_standard(train_gen, step)
                spatial_tf = None

            imgs_pt   = torch.from_numpy(
                imgs_np.transpose(0, 3, 1, 2)).float().to(device)
            labels_tf = tf.constant(labels_oh, dtype=tf.float32)

            if pt_opt:
                pt_opt.zero_grad()

            feats_pt  = backbone(imgs_pt)
            feats_var = tf.Variable(feats_pt.detach().cpu().numpy(), dtype=tf.float32)

            with tf.GradientTape(persistent=True) as tape:
                tape.watch(feats_var)
                preds    = classifier(feats_var, training=True)
                loss_val = (loss_fn(labels_tf, preds, feat_spatial=spatial_tf)
                            if use_vig else loss_fn(labels_tf, preds))

            keras_grads = tape.gradient(loss_val, classifier.trainable_variables)
            keras_opt.apply_gradients(zip(keras_grads, classifier.trainable_variables))

            if pt_opt:
                feat_grads = tape.gradient(loss_val, feats_var)
                if feat_grads is not None:
                    feats_pt.backward(
                        torch.from_numpy(feat_grads.numpy()).float().to(device))
                    pt_opt.step()
            del tape

            acc = np.mean(np.argmax(preds.numpy(), 1) == np.argmax(labels_oh, 1))
            t_loss.append(float(loss_val))
            t_acc.append(acc)

        backbone.eval()
        v_loss, v_acc = [], []
        for step in range(len(valid_gen)):
            f_np, l_oh = valid_gen[step]
            p      = classifier(tf.constant(f_np, dtype=tf.float32), training=False)
            vl_val = (loss_fn(tf.constant(l_oh, dtype=tf.float32), p, feat_spatial=None)
                      if use_vig else loss_fn(tf.constant(l_oh, dtype=tf.float32), p))
            v_loss.append(float(vl_val))
            v_acc.append(np.mean(np.argmax(p.numpy(), 1) == np.argmax(l_oh, 1)))
        backbone.train()

        el, ea = np.mean(t_loss), np.mean(t_acc)
        vl, va = np.mean(v_loss), np.mean(v_acc)
        for k, v in zip(['loss','accuracy','val_loss','val_accuracy'], [el,ea,vl,va]):
            hist[k].append(v)
        print(f"    loss={el:.4f} acc={ea:.4f} | val_loss={vl:.4f} val_acc={va:.4f}")

        if vl < best_val:
            best_val, patience_ctr = vl, 0
            classifier.save_weights(ckpt_keras)
            torch.save(backbone.state_dict(), ckpt_pt)
            print("    ✓ Best saved")
        else:
            patience_ctr += 1
            if patience_ctr >= patience:
                print(f"    Early stopping at epoch {epoch + 1}")
                break

    return hist
