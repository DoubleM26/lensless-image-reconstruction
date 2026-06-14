import torch


def collate_fn(dataset_items: list[dict]):
    result_batch = {}
    keys = dataset_items[0].keys()
    for key in keys:
        items = [item[key] for item in dataset_items]
        if len(dataset_items[0][key].shape) == 4:
            result_batch[key] = torch.vstack(items)
        else:
            result_batch[key] = torch.stack(items)

    return result_batch
