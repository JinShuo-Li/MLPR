"""ViT, native detail pyramid, deformable detection, and regional text decoder."""

import math
import torch
from torch import nn
from torch.nn import functional as F
import timm

from .geometry import inverse_sigmoid, box_corners, sample_quads


class MLP(nn.Sequential):
    def __init__(self, inp, hidden, out, layers=3):
        modules = []
        for i in range(layers):
            modules.append(nn.Linear(inp if i == 0 else hidden, out if i == layers - 1 else hidden))
            if i < layers - 1:
                modules.append(nn.ReLU())
        super().__init__(*modules)


def position_2d(h, w, d, device, dtype):
    y, x = torch.meshgrid(torch.linspace(0, 1, h, device=device), torch.linspace(0, 1, w, device=device), indexing="ij")
    frequency = 10000 ** (torch.arange(d // 4, device=device).float() / (d // 4))
    coords = [x[..., None] * 2 * math.pi / frequency, y[..., None] * 2 * math.pi / frequency]
    return torch.cat([coords[0].sin(), coords[0].cos(), coords[1].sin(), coords[1].cos()], -1).to(dtype)


class Backbone(nn.Module):
    def __init__(self, dim=256, pretrained=True, name="vit_small_patch16_224.augreg_in21k_ft_in1k"):
        super().__init__()
        self.vit = timm.create_model(name, pretrained=pretrained, num_classes=0, dynamic_img_size=True)
        self.proj = nn.Conv2d(self.vit.num_features, dim, 1)
        self.detail = nn.Sequential(
            nn.Conv2d(3, 48, 3, 2, 1), nn.GroupNorm(8, 48), nn.GELU(),
            nn.Conv2d(48, 96, 3, 2, 1), nn.GroupNorm(8, 96), nn.GELU(),
            nn.Conv2d(96, dim, 3, 2, 1), nn.GroupNorm(16, dim), nn.GELU(),
            nn.Conv2d(dim, dim, 3, 1, 1), nn.GroupNorm(16, dim), nn.GELU())
        self.down = nn.Conv2d(dim, dim, 3, 2, 1)
        self.rec_proj = nn.Sequential(nn.Conv2d(96,dim,1),nn.GroupNorm(16,dim),nn.GELU(),
                                      nn.Conv2d(dim,dim,3,padding=1,groups=dim),nn.GroupNorm(16,dim),nn.GELU())
        self.level_embed = nn.Parameter(torch.zeros(3, dim))
        nn.init.normal_(self.level_embed, std=0.02)

    def forward(self, images, valid_mask):
        patch_valid = F.max_pool2d(valid_mask[:, None].float(), 16, 16).flatten(1).bool()
        prefix = torch.ones(len(images), self.vit.num_prefix_tokens, device=images.device, dtype=torch.bool)
        attention_mask = torch.cat((prefix, patch_valid), 1)[:, None, None, :]
        tokens = self.vit.forward_features(images, attn_mask=attention_mask)
        h, w = images.shape[-2] // 16, images.shape[-1] // 16
        spatial = tokens[:, self.vit.num_prefix_tokens:].transpose(1, 2).reshape(images.shape[0], -1, h, w)
        mid = self.proj(spatial)
        detail = images
        for index, layer in enumerate(self.detail):
            detail = layer(detail)
            if index == 5:
                detail4 = detail
        high = detail + F.interpolate(mid, scale_factor=2, mode="bilinear", align_corners=False)
        recognition = self.rec_proj(detail4) + F.interpolate(mid,scale_factor=4,mode="bilinear",align_corners=False)
        rec_mask = F.interpolate(valid_mask[:,None].float(),size=recognition.shape[-2:],mode="nearest")
        recognition = recognition * rec_mask
        low = self.down(mid)
        features = [high, mid, low]
        masks = [F.interpolate(valid_mask[:, None].float(), size=f.shape[-2:], mode="nearest") for f in features]
        features = [(f + self.level_embed[i][None, :, None, None]) * mask for i, (f, mask) in enumerate(zip(features, masks))]
        return features, masks, recognition, rec_mask


class DeformableAttention(nn.Module):
    """Pure PyTorch multi-scale deformable attention, no custom CUDA extension."""
    def __init__(self, dim=256, heads=8, levels=3, points=4):
        super().__init__()
        self.heads, self.levels, self.points, self.dim = heads, levels, points, dim
        self.value = nn.Conv2d(dim, dim, 1)
        self.offsets = nn.Linear(dim, heads * levels * points * 2)
        self.weights = nn.Linear(dim, heads * levels * points)
        self.out = nn.Linear(dim, dim)
        nn.init.zeros_(self.offsets.weight)
        theta = torch.arange(heads).float() * (2 * math.pi / heads)
        radial = torch.stack((theta.cos(), theta.sin()), -1)
        radial = radial / radial.abs().amax(-1, keepdim=True)
        bias = radial[:, None, None].repeat(1, levels, points, 1)
        bias = bias * torch.arange(1, points + 1)[None, None, :, None]
        self.offsets.bias.data.copy_(bias.flatten())
        nn.init.zeros_(self.weights.weight)
        nn.init.zeros_(self.weights.bias)

    def forward(self, query, references, features, masks):
        b, q, d = query.shape
        offsets = self.offsets(query).reshape(b, q, self.heads, self.levels, self.points, 2)
        weights = self.weights(query).reshape(b, q, self.heads, self.levels * self.points).softmax(-1)
        weights = weights.reshape(b, q, self.heads, self.levels, self.points)
        total = query.new_zeros(b, q, self.heads, d // self.heads)
        for level, (feature, valid) in enumerate(zip(features, masks)):
            value = self.value(feature) * valid
            h, w = value.shape[-2:]
            value = value.reshape(b, self.heads, d // self.heads, h, w).flatten(0, 1)
            # Four-dimensional reference boxes scale local sampling offsets.
            locations = references[:, :, None, None, :2] + offsets[:, :, :, level] / self.points * references[:, :, None, None, 2:] * 0.5
            grid = locations.permute(0, 2, 1, 3, 4).reshape(b * self.heads, q, self.points, 2)
            samples = F.grid_sample(value, (grid * 2 - 1).to(value.dtype), align_corners=False)
            samples = samples.reshape(b, self.heads, d // self.heads, q, self.points).permute(0, 3, 1, 4, 2)
            total = total + (samples * weights[:, :, :, level, :, None]).sum(3)
        return self.out(total.flatten(2))


class DetectionLayer(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(dim, heads, dropout=0.0, batch_first=True)
        self.cross_attn = DeformableAttention(dim, heads)
        self.ffn = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))
        self.norms = nn.ModuleList([nn.LayerNorm(dim) for _ in range(3)])

    def forward(self, query, position, refs, features, masks, attention_mask=None):
        qp = query + position
        result = self.self_attn(qp, qp, query, attn_mask=attention_mask, need_weights=False)[0]
        query = self.norms[0](query + result)
        query = self.norms[1](query + self.cross_attn(query + position, refs, features, masks))
        return self.norms[2](query + self.ffn(query))


class TextDecoder(nn.Module):
    def __init__(self, vocab_size, dim=256, heads=8, layers=4, max_length=16, province_token_ids=None, city_o_token_id=None):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, dim, padding_idx=0)
        self.positions = nn.Parameter(torch.randn(max_length + 2, dim) * 0.02)
        block = nn.TransformerDecoderLayer(dim, heads, dim * 4, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(block, layers, norm=nn.LayerNorm(dim))
        self.output = nn.Linear(dim, vocab_size)
        self.max_length = max_length
        self.province_token_ids = province_token_ids or []
        self.city_o_token_id = city_o_token_id

    def forward(self, tokens, memory, valid=None, province_bias=None):
        x = self.embedding(tokens) + self.positions[:tokens.shape[1]]
        causal = torch.ones(tokens.shape[1], tokens.shape[1], device=tokens.device, dtype=torch.bool).triu(1)
        logits = self.output(self.decoder(x, memory, tgt_mask=causal, memory_key_padding_mask=None if valid is None else ~valid))
        if province_bias is not None:
            logits[:,0,self.province_token_ids] += province_bias.to(logits.dtype)
        if self.city_o_token_id is not None:
            allowed = torch.arange(tokens.shape[1],device=tokens.device)==1
            logits[...,self.city_o_token_id] = logits[...,self.city_o_token_id].masked_fill(~allowed,-1e4)
        return logits

    @torch.no_grad()
    def generate(self, memory, tokenizer, valid=None, province_bias=None):
        tokens = torch.full((len(memory), 1), tokenizer.BOS, device=memory.device, dtype=torch.long)
        scores, score_masks, done = [], [], torch.zeros(len(memory), dtype=torch.bool, device=memory.device)
        for _ in range(self.max_length + 1):
            logits = self(tokens, memory, valid, province_bias=province_bias)[:, -1].float()
            logits[:, [tokenizer.PAD, tokenizer.BOS, tokenizer.UNK]] = -float("inf")
            probs = logits.softmax(-1)
            values, next_token = probs.max(-1)
            scores.append(values)
            score_masks.append(~done)
            next_token = torch.where(done, tokenizer.EOS, next_token)
            tokens = torch.cat((tokens, next_token[:, None]), 1)
            done |= next_token == tokenizer.EOS
            if done.all():
                break
        active = torch.stack(score_masks, 1)
        confidence = ((torch.stack(scores, 1).clamp(min=1e-8).log() * active).sum(1) / active.sum(1).clamp(min=1)).exp()
        texts = [tokenizer.decode_prediction(row[:self.max_length]) for row in tokens[:, 1:].tolist()]
        return texts, confidence, ~done


class PlateModel(nn.Module):
    def __init__(self, vocab_size, pretrained=True, dim=256, num_queries=16, detection_layers=6, text_layers=4, heads=8, max_length=16, backbone="vit_small_patch16_224.augreg_in21k_ft_in1k", native_roi=False, province_token_ids=None, city_o_token_id=None):
        super().__init__()
        self.num_queries, self.dim = num_queries, dim
        self.backbone = Backbone(dim, pretrained, backbone)
        self.queries = nn.Embedding(num_queries, dim)
        nn.init.normal_(self.queries.weight, std=0.02)
        side = math.ceil(math.sqrt(num_queries))
        y, x = torch.meshgrid(torch.arange(side), torch.arange(side), indexing="ij")
        centers = (torch.stack((x, y), -1).reshape(-1, 2)[:num_queries] + 0.5) / side
        refs = torch.cat((centers, torch.tensor([0.12, 0.04]).expand(num_queries, 2)), 1)
        self.references = nn.Parameter(inverse_sigmoid(refs))
        self.ref_position = MLP(4, dim, dim, layers=2)
        self.layers = nn.ModuleList([DetectionLayer(dim, heads) for _ in range(detection_layers)])
        self.box_heads = nn.ModuleList([MLP(dim, dim, 4) for _ in self.layers])
        self.class_heads = nn.ModuleList([nn.Linear(dim, 2) for _ in self.layers])
        self.corner_head = MLP(dim, dim, 8)
        self.type_head = nn.Linear(dim, 4)
        self.dn_embedding = nn.Embedding(2, dim)
        for head in self.box_heads:
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
        nn.init.zeros_(self.corner_head[-1].weight)
        nn.init.zeros_(self.corner_head[-1].bias)
        self.text = TextDecoder(vocab_size, dim, heads, text_layers, max_length, province_token_ids, city_o_token_id)
        self.native_roi = native_roi
        if native_roi:
            if not province_token_ids or len(province_token_ids)!=31:
                raise ValueError('Native model requires an explicit 31-province vocabulary map')
            from .native_roi import NativeEncoder, ProvinceHead
            self.native_encoder = NativeEncoder(self.backbone)
            self.province_head = ProvinceHead(dim,31)
            self.native_gate = nn.Parameter(torch.tensor(-2.))
            self.register_buffer('native_updates',torch.zeros((),dtype=torch.long))

    def native_progress(self):
        return (self.native_updates.float()/500).clamp(max=1)

    def province_bias(self, logits):
        if logits is None:
            return None
        return .25*self.native_progress()*(logits.float().log_softmax(-1)+math.log(31))

    def forward(self, images, valid_mask, dn=None):
        features, masks, recognition, rec_mask = self.backbone(images, valid_mask)
        b = len(images)
        query = self.queries.weight[None].expand(b, -1, -1)
        refs = self.references.sigmoid()[None].expand(b, -1, -1)
        attn_mask = None
        if dn is not None:
            query = torch.cat((query, self.dn_embedding(dn["labels"])), 1)
            refs = torch.cat((refs, dn["boxes"]), 1)
            attn_mask = dn["attention_mask"]
        outputs = []
        for layer, box_head, cls_head in zip(self.layers, self.box_heads, self.class_heads):
            query = layer(query, self.ref_position(refs), refs, features, masks, attn_mask)
            boxes = (box_head(query) + inverse_sigmoid(refs)).sigmoid()
            outputs.append({"logits": cls_head(query), "boxes": boxes})
            refs = boxes.detach()
        result = {k: v[:, :self.num_queries] for k, v in outputs[-1].items()}
        boxes = result["boxes"]
        result["quads"] = box_corners(boxes) + self.corner_head(query[:, :self.num_queries]).reshape(b, self.num_queries, 4, 2).tanh() * boxes[..., None, 2:] * 0.25
        result["types"] = self.type_head(query[:, :self.num_queries])
        result["instances"] = query[:, :self.num_queries]
        result["aux"] = [{k: v[:, :self.num_queries] for k, v in out.items()} for out in outputs[:-1]]
        result["dn"] = None if dn is None else {k: v[:, self.num_queries:] for k, v in outputs[-1].items()}
        result["features"], result["feature_masks"] = features, masks
        result["recognition_features"], result["recognition_mask"] = recognition, rec_mask
        return result

    def regions(self, outputs, batch_ids, quads, instances, return_province=False):
        sampled = sample_quads(outputs["recognition_features"], batch_ids, quads, size=(8, 32))
        valid = sample_quads(outputs["recognition_mask"], batch_ids, quads, size=(8, 32)).flatten(1) > 0.5
        province_logits = None
        if self.native_roi and len(batch_ids):
            from .native_roi import crop_native_regions
            crops, mask = crop_native_regions(outputs,batch_ids,quads)
            pixels = torch.from_numpy(crops).permute(0,3,1,2).to(sampled.device).float()/255
            pixels = (pixels-pixels.new_tensor([.485,.456,.406])[None,:,None,None])/pixels.new_tensor([.229,.224,.225])[None,:,None,None]
            feature = self.native_encoder(pixels)
            native_valid = torch.from_numpy(mask).to(sampled.device)[:,None].float()/255
            feature_mask = F.interpolate(native_valid,size=feature.shape[-2:],mode='nearest')>.5
            feature = feature*feature_mask
            native_position = position_2d(*feature.shape[-2:],self.dim,feature.device,feature.dtype).flatten(0,1)[None]
            province_logits = self.province_head(feature,feature_mask,native_position)
            sampled = sampled+self.native_progress()*self.native_gate.sigmoid()*F.adaptive_avg_pool2d(feature,(8,32))
            valid = valid | (F.interpolate(native_valid,size=(8,32),mode='nearest').flatten(1)>.5)
        # An entirely off-image region gets a neutral sentinel, preventing NaNs.
        empty = ~valid.any(1)
        valid[empty, 0] = True
        pos = position_2d(8, 32, self.dim, sampled.device, sampled.dtype).reshape(1, 256, self.dim)
        memory = sampled.flatten(2).transpose(1, 2) + pos + instances[:, None]
        return (memory,valid,province_logits) if return_province else (memory, valid)

    def parameter_counts(self):
        return {"total": sum(p.numel() for p in self.parameters()), "trainable": sum(p.numel() for p in self.parameters() if p.requires_grad), "backbone": sum(p.numel() for p in self.backbone.vit.parameters())}
