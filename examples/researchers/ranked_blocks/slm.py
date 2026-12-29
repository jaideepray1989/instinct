"""Reviewed slm blocks from the ranked memory study. Keep source text stable."""

from ..reserve import ReviewedBlock

BLOCKS = {
    "discovery.slm.call-or-index": (
        ReviewedBlock(
            card="ngram",
            name="receiver_shape_suffixes",
            description=(
                "Orient width-two and width-four filters toward the prediction edge, "
                "using letter identity tied across cases and separate case channels. Pool "
                "name and dotted receiver independently. Expose the receiver’s width and "
                "case, nearby nonblank punctuation, bracket history and whether the "
                "window ends inside a name."
            ),
            source="""import torch
from torch import nn
from torch.nn import functional as F


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        b = torch.arange(129)
        lo = (b >= 97) & (b <= 122)
        up = (b >= 65) & (b <= 90)
        dig = (b >= 48) & (b <= 57)
        space = (b == 32) | (b == 9)
        word = lo | up | dig | (b == 95)
        opening = (b == 40) | (b == 91) | (b == 123)
        closing = (b == 41) | (b == 93) | (b == 125)
        quote = (b == 34) | (b == 39)
        compare = (b == 60) | (b == 62) | (b == 33)
        op = (b == 43) | (b == 45) | (b == 42) | (b == 47) | (b == 37)
        kinds = torch.stack((lo, up, dig, b == 95, space, b == 10, b == 46, b == 44,
                             b == 58, b == 61, b == 40, b == 41, b == 91, b == 93,
                             b == 123, b == 125, b == 39, b == 34, b == 96, b == 92,
                             b == 35, compare, op, opening, closing, quote), 1)
        self.register_buffer('kind', kinds.float())
        self.register_buffer('word', word)
        self.register_buffer('space', space)
        self.register_buffer('letters', lo | up)
        d = kinds.size(1)
        # Keep case in syntax channels and tie alphabetic spelling across cases.
        folded = torch.where(up, b + 32, b)
        self.register_buffer('alphabet', torch.stack([folded == i for i in range(97, 123)], 1).float())
        self.letters_drop = nn.Dropout(0.18)
        self.two = nn.Conv1d(d + 26, 14, 2)
        self.four = nn.Conv1d(d + 26, 14, 4)
        self.hidden = nn.Sequential(nn.Linear(6 * d + 4 + 14 + 3 * 26 + 5 * 28 + 35, 48), nn.Tanh(), nn.Dropout(0.31))
        self.readout = nn.Linear(48 + 35, 2)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def classify(self, raw, signals):
        h = self.hidden(torch.cat((raw, signals), 1))
        y = self.readout(torch.cat((h, signals), 1))
        return 3 * torch.tanh(y / 3)

    def sample(self, v, i):
        valid = (i >= 0) & (i < v.size(1))
        pos = i.clamp(0, v.size(1) - 1)
        picked = v.gather(1, pos.unsqueeze(-1).expand(-1, -1, v.size(2)))
        return (picked * valid.unsqueeze(-1)).flatten(1)

    def mean(self, v, mask):
        w = mask.float()
        return (v * w.unsqueeze(2)).sum(1) / w.sum(1, keepdim=True).clamp_min(1)

    def forward(self, x):
        s = x.flip(1)
        k, a = self.kind[s], self.alphabet[s]
        pos = torch.arange(s.size(1), device=x.device).view(1, -1)
        names, blanks = self.word[s], self.space[s]
        mask = names.long().cumprod(1).bool()
        n = mask.sum(1, keepdim=True)
        part = (names & s.ne(95)).long().cumprod(1).bool()
        m = part.sum(1, keepdim=True)
        # Stop at the next nonblank, without crossing a line break.
        edge = (mask | blanks).long().cumprod(1).sum(1, keepdim=True)
        first = self.sample(k, n - 1)
        prev = self.sample(k, edge)
        sep = self.sample(k, n)
        context = self.sample(k, edge + 1)
        left_line = s.ne(10).long().cumprod(1).bool()
        hist = k.sum(1)
        local = (k * (left_line & ~mask).unsqueeze(2)).sum(1)
        shape = (k[:, :, :4] * mask.unsqueeze(2)).sum(1)
        spread = F.one_hot(n.flatten().clamp_max(13), 14).float()
        # The member to the right of a dot and its receiver have different roles.
        rx = (names | (pos <= n)).long().cumprod(1).bool() & (pos > n)
        width = rx.sum(1, keepdim=True)
        receiver = (k[:, :, :4] * rx.unsqueeze(2)).sum(1)
        dot = sep[:, 6:7].bool()
        label = torch.cat((n == 0, n == 1, n == 2, (n >= 3) & (n <= 4),
                           n >= 8, n >= 12, m < n, m == 1,
                           first[:, 3:4].bool(), first[:, 1:2].bool(),
                           shape[:, 1:2].eq(n) & n.gt(0),
                           shape[:, 1:2].gt(0) & shape[:, :1].gt(0),
                           k[:, 0, 3:4].bool(), s[:, :1].eq(115) & n.gt(1)), 1)
        receiver_cues = torch.cat((dot, dot & width.eq(1), dot & width.eq(2),
                                   dot & width.eq(2) & receiver[:, :1].eq(2),
                                   dot & receiver[:, 1:2].gt(0),
                                   dot & context[:, 24:25].bool(),
                                   dot & width.gt(3)), 1)
        # Grouping after a blank or operator deserves its own local context.
        indent = edge - n
        anonymous = n == 0
        square = hist[:, 12:14].sum(1, keepdim=True) > 0
        letter = prev[:, :2].sum(1, keepdim=True) > 0
        placement = torch.cat((indent > 0, indent > 1, prev[:, 5:6] > 0,
                               prev[:, 7:8] > 0, prev[:, 8:9] > 0,
                               prev[:, 9:10] > 0, prev[:, 10:11] > 0,
                               letter, letter & ~anonymous,
                               square, square & anonymous, anonymous & letter,
                               anonymous & prev[:, 22:23].bool(),
                               anonymous & hist[:, 21:22].gt(1)), 1)
        cues = torch.cat((1.7 * label.float(), 1.8 * receiver_cues.float(),
                          1.6 * placement.float()), 1)
        # Reversed, right-padded filters start at each prospective suffix.
        z = torch.cat((1.4 * k, 1.8 * self.letters_drop(a)), 2).transpose(1, 2)
        g = F.gelu(torch.cat((self.two(F.pad(z, (0, 1))),
                              self.four(F.pad(z, (0, 3)))), 1)).transpose(1, 2)
        spell = self.letters_drop(torch.cat((a[:, 0], self.sample(a, n - 1),
                                             self.mean(a, mask)), 1))
        raw = torch.cat((1.4 * k[:, 0], 0.9 * first, 1.2 * sep, 1.4 * prev,
                         0.5 * hist.sqrt(), 0.6 * local.sqrt(), 0.7 * shape.sqrt(),
                         1.7 * spread, 1.1 * spell, g[:, 0], self.sample(g, edge),
                         self.mean(g, mask), self.mean(g, rx) * dot, 0.5 * g.mean(1)), 1)
        return self.classify(raw, cues)
""",
        ),
    ),
    "discovery.slm.letter-case": (
        ReviewedBlock(
            card="ngram",
            name="word_and_sentence_transitions",
            description=(
                "Tie two- and four-byte class convolutions across the two outward-facing "
                "fragments. Combine their gap responses with case transitions, consonant "
                "and vowel context, word endings, sentence punctuation beyond whitespace "
                "and the start of the following word."
            ),
            source="""import torch
from torch import nn
from torch.nn import functional as F

class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        b = torch.arange(129)
        lo = (b >= 97) & (b <= 122)
        up = (b >= 65) & (b <= 90)
        dig = (b >= 48) & (b <= 57)
        blank = (b == 32) | (b == 9)
        arith = (b == 43) | (b == 45) | (b == 42) | (b == 47) | (b == 37) | (b == 38) | (b == 124)
        comp = (b == 60) | (b == 62) | (b == 33) | (b == 126)
        k = torch.stack((lo, up, dig, b == 95, blank, b == 10, b == 46, b == 44, b == 58, b == 61,
                         b == 40, b == 41, (b == 91) | (b == 123), (b == 93) | (b == 125),
                         b == 34, b == 39, b == 96, b == 35, comp, arith, b == 92, b == 45), 1)
        self.register_buffer('kinds', k.float())
        self.register_buffer('blank', blank)
        self.register_buffer('name', lo | up | dig | (b == 95))
        self.register_buffer('letters', lo | up)
        vowel = (b == 97) | (b == 101) | (b == 105) | (b == 111) | (b == 117) | (b == 121)
        self.register_buffer('vowel', vowel | (up & vowel[(b + 32).clamp_max(128)]))
        self.short = nn.Conv1d(22, 8, 2)
        self.longer = nn.Conv1d(22, 8, 4)
        self.hidden = nn.Sequential(nn.Dropout(0.12), nn.Linear(172, 36), nn.Tanh(), nn.Dropout(0.34))
        self.readout = nn.Linear(36 + 12, 2)

    def at(self, v, indices):
        t = indices.clamp(0, v.size(1) - 1).long()
        a = v.gather(1, t.unsqueeze(2).expand(-1, -1, v.size(2)))
        return (a * (indices < v.size(1)).unsqueeze(2)).flatten(1)

    def encode(self, k):
        z = 2.0 * k.transpose(1, 2)
        u = self.short(F.pad(z, (0, 1)))
        v = self.longer(F.pad(z, (0, 3)))
        return torch.cat((u, v), 1).transpose(1, 2).tanh()

    def forward(self, x):
        s = torch.cat((x[:, :12].flip(1), x[:, 12:]), 0).long()
        k = self.kinds[s]
        letters = self.letters[s]
        whitespace = self.blank[s] | (s == 10)
        mask = letters.long().cumprod(1)
        length = mask.sum(1, keepdim=True)
        caps = (mask * k[:, :, 1]).sum(1, keepdim=True)
        low = (mask * k[:, :, 0]).sum(1, keepdim=True)
        spaces = whitespace.long().cumprod(1).sum(1, keepdim=True)
        # Locate the next word beyond this alphabetic run and any whitespace.
        following = (mask.bool() | whitespace).long().cumprod(1).sum(1, keepdim=True)
        initial = self.at(k, following)
        spaced = self.at(k, spaces)
        stop = self.at(k, length)
        flags = torch.cat((length > 0, length == 1, length >= 4, caps > 0, caps > 1, low > 0,
                           (caps > 0) & (low > 0), spaces > 0, spaces > 1, spaces >= 4,
                           initial[:, 1:2] > 0, self.vowel[s[:, :1]], stop[:, 3:4] > 0), 1).float()
        # Conditions on the gap as opposed to independent fragment histograms.
        left, right = k[:, 0].chunk(2)
        lo_l, lo_r = left[:, 0:1] > 0, right[:, 0:1] > 0
        up_l, up_r = left[:, 1:2] > 0, right[:, 1:2] > 0
        ltr_l, ltr_r = lo_l | up_l, lo_r | up_r
        inner = ltr_l & ltr_r
        cap_l, cap_r = (caps > 0).chunk(2)
        v_l, v_r = self.vowel[s[:, :1]].chunk(2)
        pad = spaces.chunk(2)[0]
        pre = spaced.chunk(2)[0]
        nxt = initial.chunk(2)[1]
        after = stop.chunk(2)[1]
        first = (~ltr_l) & ltr_r
        white = pad > 0
        gap = pad > 1
        stop_mark = white & ((pre[:, 6:7] + pre[:, 17:18] + pre[:, 8:9]) > 0)
        syntax = (after[:, 3:4] + after[:, 6:8].sum(1, keepdim=True) +
                  after[:, 9:14].sum(1, keepdim=True)) > 0
        title = (nxt[:, 1:2] > 0) & (following.chunk(2)[1] > length.chunk(2)[1])
        plain = inner & ~(cap_l | cap_r)
        mixed = inner & (cap_l | cap_r) & ~(up_l & up_r)
        consonants = inner & ~v_l & ~v_r
        pair = torch.cat((inner, first, ~ltr_l & ~ltr_r, lo_l & ~ltr_r, up_l & ~ltr_r,
                          lo_l & lo_r, up_l & up_r, lo_l & up_r, plain, mixed,
                          consonants, mixed & consonants, mixed & v_l, first & cap_r,
                          first & syntax, white & syntax, white & title, white & (pre[:, :1] > 0),
                          gap & syntax, gap & ~syntax, stop_mark, title, syntax, cap_l | cap_r,
                          first & (left[:, 3:4] > 0), (right[:, 3:4] > 0) & lo_l), 1).float()
        # Tied filters, side-specific readouts. No windows span the missing byte.
        g = self.encode(k)
        halves = torch.cat((2.1 * k[:, 0], 1.1 * flags, 0.85 * g[:, 0]), 1)
        features = torch.cat((*halves.chunk(2), 1.55 * pre * white, 0.9 * after,
                              1.8 * pair), 1)
        skip = 2.0 * pair[:, [2,3,4,6,8,11,13,16,18,19,20,24]]
        delta = self.readout(torch.cat((self.hidden(features), skip), 1))
        return 4.0 * torch.tanh(delta * 0.25)
""",
        ),
    ),
    "discovery.slm.line-wrap": (
        ReviewedBlock(
            card="ngram",
            name="terminal_line_roles",
            description=(
                "Learn two- and four-byte filters over character classes. Apply the same "
                "filters at the endpoint, the final word boundary and the beginning of "
                "the last nonempty line. Keep a direct path from the endpoint and layout "
                "indicators to the logits."
            ),
            source="""import torch
from torch import nn
from torch.nn import functional as F

class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        b = torch.arange(129)
        lo = (b >= 97) & (b <= 122)
        up = (b >= 65) & (b <= 90)
        dig = (b >= 48) & (b <= 57)
        blank = (b == 32) | (b == 9)
        arith = (b == 43) | (b == 45) | (b == 42) | (b == 47) | (b == 37) | (b == 38) | (b == 124)
        comp = (b == 60) | (b == 62) | (b == 33) | (b == 126)
        k = torch.stack((lo, up, dig, b == 95, blank, b == 10, b == 46, b == 44, b == 58, b == 61,
                         b == 40, b == 41, (b == 91) | (b == 123), (b == 93) | (b == 125),
                         b == 34, b == 39, b == 96, b == 35, comp, arith, b == 92, b == 45), 1)
        self.register_buffer('kinds', k.float())
        self.register_buffer('blank', blank)
        self.register_buffer('name', lo | up | dig | (b == 95))
        self.register_buffer('letters', lo | up)
        self.short = nn.Conv1d(22, 8, 2)
        self.longer = nn.Conv1d(22, 8, 4)
        self.hidden = nn.Sequential(nn.Dropout(0.07), nn.Linear(203, 48), nn.Tanh(), nn.Dropout(0.28))
        self.readout = nn.Linear(48 + 22 + 9, 2)

    def at(self, v, indices):
        t = indices.clamp(0, v.size(1) - 1).long()
        a = v.gather(1, t.unsqueeze(2).expand(-1, -1, v.size(2)))
        return (a * (indices < v.size(1)).unsqueeze(2)).flatten(1)

    def encode(self, k):
        z = 2.0 * k.transpose(1, 2)
        u = self.short(F.pad(z, (0, 1)))
        v = self.longer(F.pad(z, (0, 3)))
        return torch.cat((u, v), 1).transpose(1, 2).tanh()

    def forward(self, x):
        s = x.long().flip(1)
        k = self.kinds[s]
        p = torch.arange(s.size(1), device=s.device)[None, :]
        # Traverse the visible body, treating terminal newlines as separators.
        nl = s == 10
        pad = self.blank[s]
        breaks = nl.long().cumprod(1).sum(1, keepdim=True)
        row = (p >= breaks) & (nl.long().cumsum(1) == breaks)
        width = row.sum(1, keepdim=True)
        leading = (pad | ~row).long().flip(1).cumprod(1).flip(1).bool() & row
        body = row & ~leading
        count = body.sum(1, keepdim=True)
        first = breaks + (count - 1).clamp_min(0)
        left = breaks + width
        indent = width - count
        # Roles of the last token, its line and the separator before it.
        run = self.name[s].long().cumprod(1)
        length = run.sum(1, keepdim=True)
        shape = (k[:, :, :4] * run.unsqueeze(2)).sum(1)
        inside = (k * body.unsqueeze(2)).sum(1)
        before = ((s.gather(1, (left+1).clamp_max(23)) == 10) & (left+1 < 24))
        prior = self.at(k, breaks)
        start = self.at(k, first)
        at_end = k[:, 0]
        word = length > 0
        one = word & (count == length)
        title = one & (start[:, 1:2] > 0) & (shape[:, 1:2] == 1) & (length >= 3)
        op = (at_end[:, 18:20].sum(1, keepdim=True) + at_end[:, 9:10]) > 0
        closed = (at_end[:, 10:16].sum(1, keepdim=True) > 0)
        layout = torch.cat((breaks == 1, breaks > 1, left < 24, before,
                            indent > 0, indent >= 2, indent >= 4, count <= 8,
                            word, one, title, title & before, length == 1, length >= 5,
                            shape[:, 3:4] > 0, inside[:, 4:5] > 0, inside[:, 9:10] > 0,
                            inside[:, 7:8] > 1, inside[:, 10:11] > inside[:, 11:12],
                            inside[:, 17:18] > 0, (s[:, 1:2] == 32) & ~word, op, closed), 1).float()
        # Keep a direct calibrated path for sharply different endpoint roles.
        skip = torch.cat((3.5 * at_end, 1.9 * layout[:, [0,1,8,9,10,11,20,21,22]]), 1)
        grams = self.encode(k)
        features = torch.cat((4.0 * at_end, 1.4 * k[:, 1], 1.8 * prior,
                              1.0 * start, 0.8 * self.at(k, length) * word,
                              0.65 * inside.sqrt().clamp_max(2.0), 1.45 * layout,
                              1.25 * grams[:, 0], 0.65 * self.at(grams, first),
                              0.65 * self.at(grams, length) * word), 1)
        delta = self.readout(torch.cat((self.hidden(features), skip), 1))
        return 4.0 * torch.tanh(delta * 0.25)
""",
        ),
    ),
    "discovery.slm.list-boundary": (
        ReviewedBlock(
            card="ngram",
            name="clause_and_gap_grams",
            description=(
                "Use width-three and width-five convolutions across the missing byte and "
                "pool by side, restricting the left mean to the current line. Additional "
                "fixed filters group Python header and logical keywords by role. Keep "
                "assignment, comparison and nesting signals explicit."
            ),
            source="""import torch
from torch import nn
from torch.nn import functional as F


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        b = torch.arange(129)
        lo = (b >= 97) & (b <= 122)
        up = (b >= 65) & (b <= 90)
        dig = (b >= 48) & (b <= 57)
        space = (b == 32) | (b == 9)
        word = lo | up | dig | (b == 95)
        opening = (b == 40) | (b == 91) | (b == 123)
        closing = (b == 41) | (b == 93) | (b == 125)
        quote = (b == 34) | (b == 39)
        compare = (b == 60) | (b == 62) | (b == 33)
        op = (b == 43) | (b == 45) | (b == 42) | (b == 47) | (b == 37)
        kinds = torch.stack((lo, up, dig, b == 95, space, b == 10, b == 46, b == 44,
                             b == 58, b == 61, b == 40, b == 41, b == 91, b == 93,
                             b == 123, b == 125, b == 39, b == 34, b == 96, b == 92,
                             b == 35, compare, op, opening, closing, quote), 1)
        self.register_buffer('kind', kinds.float())
        self.register_buffer('word', word)
        self.register_buffer('space', space)
        self.register_buffer('letters', lo | up)
        d = kinds.size(1)
        # A lexical filter matches a whole Python keyword, including both edges.
        headers = ('if', 'elif', 'else', 'while', 'for', 'with', 'try', 'except',
                   'finally', 'def', 'class', 'match', 'case')
        logical = ('and', 'or', 'not', 'is', 'in')
        keys = headers + logical
        chars = torch.stack([b == i for i in range(97, 123)] + [~word], 1)
        filters = torch.zeros(len(keys), 27, 9)
        for r, key in enumerate(keys):
            filters[r, 26, 0] = 1
            filters[r, 26, len(key) + 1] = 1
            for j, c in enumerate(key):
                filters[r, ord(c) - 97, j + 1] = 1
        self.register_buffer('alpha', chars.float())
        self.register_buffer('filters', filters)
        self.register_buffer('threshold', filters.sum((1, 2)) - 0.5)
        self.n_header = len(headers)
        self.three = nn.Conv1d(d, 12, 3, padding=1)
        self.five = nn.Conv1d(d, 12, 5, padding=2)
        self.hidden = nn.Sequential(nn.Linear(7 * d + 4 * 24 + 6 + 36, 48), nn.Tanh(), nn.Dropout(0.18))
        self.readout = nn.Linear(48 + 36, 2)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def classify(self, raw, signals):
        h = self.hidden(torch.cat((raw, signals), 1))
        y = self.readout(torch.cat((h, signals), 1))
        return 3.5 * torch.tanh(y / 3.5)

    def sample(self, v, i):
        valid = (i >= 0) & (i < v.size(1))
        pos = i.clamp(0, v.size(1) - 1)
        picked = v.gather(1, pos.unsqueeze(-1).expand(-1, -1, v.size(2)))
        return (picked * valid.unsqueeze(-1)).flatten(1)

    def mean(self, v, mask):
        w = mask.float()
        return (v * w.unsqueeze(2)).sum(1) / w.sum(1, keepdim=True).clamp_min(1)

    def forward(self, x):
        k = self.kind[x]
        left, right = x[:, :18], x[:, 18:]
        l, r = k[:, :18], k[:, 18:]
        this_line = left.ne(10).long().flip(1).cumprod(1).flip(1).bool()
        line = left.masked_fill(~this_line, 0)
        text = self.alpha[F.pad(line, (1, 7))].transpose(1, 2)
        matches = F.conv1d(text, self.filters).amax(2) > self.threshold
        header = matches[:, :self.n_header].any(1, keepdim=True)
        logical = matches[:, self.n_header:].any(1, keepdim=True)

        # Separate indentation from word breaks and compact assignment from comparison.
        ink = this_line & ~self.space[left]
        internal = self.space[left] & this_line & ink.long().cumsum(1).gt(0)
        single = internal[:, 1:-1] & ink[:, :-2] & ink[:, 2:]
        eq = line.eq(61)
        compare = ((eq[:, :-1] & eq[:, 1:]).any(1, keepdim=True)
                   | (line.eq(60) | line.eq(62) | line.eq(33)).any(1, keepdim=True))
        assigned = eq.any(1, keepdim=True) & ~compare
        line_sum = (l * this_line.unsqueeze(-1)).sum(1)
        has_space = self.space[right[:, :1]]
        has_break = right[:, :1].eq(10)
        right_at = self.space[right].long().cumprod(1).sum(1, keepdim=True)
        following = self.sample(r, right_at)
        left_run = self.word[left].flip(1).long().cumprod(1).sum(1, keepdim=True)
        intro = self.sample(l, 17 - left_run)
        # Signed bracket excursions keep the gap-facing scopes separate.
        delta = l[:, :, 10:16:2] - l[:, :, 11:16:2]
        depth = delta.flip(1).cumsum(1)
        brackets = torch.cat((depth.amax(1), depth.amin(1)), 1).clamp(-2, 2)
        lexical = torch.cat((header, logical, compare, assigned,
                             single.any(1, keepdim=True), internal.sum(1, keepdim=True) > 1,
                             line_sum[:, 7:8] > 0, line_sum[:, 8:9] > 0,
                             line_sum[:, 20:21] > 0, line.eq(45).any(1, keepdim=True),
                             l[:, -1, 11:12] > 0, l[:, -1, 25:26] > 0), 1).float()
        continuation = torch.cat((self.space[left[:, -1:]], has_space, has_break,
                                  ~(has_space | has_break), right_at > 1,
                                  left[:, -1:].eq(91), right[:, :1].eq(41)), 1).float()
        pair = torch.cat((l[:, -1, 25:26] * following[:, 12:13],
                          l[:, -1, 25:26] * following[:, 25:26],
                          l[:, -1, 4:5] * has_space,
                          l[:, -1, 8:9] * has_space, following[:, 20:21]), 1)
        cues = torch.cat((1.4 * lexical, 2.0 * lexical * has_break,
                          2.3 * continuation, 1.9 * pair), 1)
        # Both sides of the gap contribute to each gap-local convolution.
        v = k.transpose(1, 2) * 1.6
        g = F.gelu(torch.cat((self.three(v), self.five(v)), 1)).transpose(1, 2)
        raw = torch.cat((1.6 * l[:, -1], 1.6 * r[:, 0], 0.9 * l[:, -2], 1.1 * following,
                         0.85 * intro, 0.65 * line_sum.sqrt(), 0.65 * r.sum(1).sqrt(),
                         1.1 * brackets, g[:, 17:19].flatten(1),
                         self.mean(g[:, :18], this_line), g[:, 18:].mean(1)), 1)
        return self.classify(raw, cues)
""",
        ),
    ),
    "discovery.slm.literal-style": (
        ReviewedBlock(
            card="ngram",
            name="quotation_run_context",
            description=(
                "Pair and five-byte convolutions read byte classes and visible marks. "
                "Keep separate responses at byte one, at the first unescaped quote, "
                "before that quote and over the window. A second path summarizes adjacent "
                "runs, separated pairs, word breaks and the next line."
            ),
            source="""import torch
from torch import nn
from torch.nn import functional as F


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        b = torch.arange(129)
        lo = (b >= 97) & (b <= 122)
        up = (b >= 65) & (b <= 90)
        dig = (b >= 48) & (b <= 57)
        space = (b == 32) | (b == 9)
        word = lo | up | dig | (b == 95)
        opening = (b == 40) | (b == 91) | (b == 123)
        closing = (b == 41) | (b == 93) | (b == 125)
        quote = (b == 34) | (b == 39)
        compare = (b == 60) | (b == 62) | (b == 33)
        op = (b == 43) | (b == 45) | (b == 42) | (b == 47) | (b == 37)
        kinds = torch.stack((lo, up, dig, b == 95, space, b == 10, b == 46, b == 44,
                             b == 58, b == 61, b == 40, b == 41, b == 91, b == 93,
                             b == 123, b == 125, b == 39, b == 34, b == 96, b == 92,
                             b == 35, compare, op, opening, closing, quote), 1)
        self.register_buffer('kind', kinds.float())
        self.register_buffer('word', word)
        self.register_buffer('space', space)
        self.register_buffer('letters', lo | up)
        d = kinds.size(1)
        self.pairs = nn.Conv1d(d + 2, 12, 2)
        self.grams = nn.Conv1d(d + 2, 12, 5, padding=2)
        self.hidden = nn.Sequential(nn.Linear(6 * d + 4 * 24 + 31, 48), nn.Tanh(), nn.Dropout(0.22))
        self.readout = nn.Linear(48 + 31, 2)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def classify(self, raw, signals):
        h = self.hidden(torch.cat((raw, signals), 1))
        y = self.readout(torch.cat((h, signals), 1))
        return 3.5 * torch.tanh(y / 3.5)

    def sample(self, v, i):
        valid = (i >= 0) & (i < v.size(1))
        pos = i.clamp(0, v.size(1) - 1)
        picked = v.gather(1, pos.unsqueeze(-1).expand(-1, -1, v.size(2)))
        return (picked * valid.unsqueeze(-1)).flatten(1)

    def mean(self, v, mask):
        w = mask.float()
        return (v * w.unsqueeze(2)).sum(1) / w.sum(1, keepdim=True).clamp_min(1)

    def forward(self, x):
        k = self.kind[x]
        q = k[:, :, 16:18]
        p = torch.arange(x.size(1), device=x.device).view(1, -1)
        # Number of consecutive backslashes strictly before each byte.
        prev = torch.where(x.ne(92), p + 1, 0).cummax(1).values
        escaped = (p - F.pad(prev[:, :-1], (1, 0))).remainder(2).bool()
        quotes = q * (~escaped).unsqueeze(-1)
        visible = quotes.sum(2).bool()
        order = visible.long().cumsum(1)
        first = visible & (order == 1)
        seen = first.any(1, keepdim=True)
        at = first.long().argmax(1, keepdim=True)
        mark = (quotes * first.unsqueeze(2)).sum(1)
        before = order.eq(0)
        inside = (order == 1) & ~visible
        counts = quotes.sum(1)
        before_k = (k * before.unsqueeze(2)).sum(1)
        body = k.sum(1)

        # Distinguish a short embedded pair from a run of adjacent quotes.
        adjacent = (quotes[:, 1:] * quotes[:, :-1]).amax(1)
        repeated = (counts > 1) & mark.bool()
        interior = (inside & self.word[x]).any(1, keepdim=True)
        blanks = self.space[x]
        breaks = x.eq(10)
        letter = self.letters[x]
        contraction = k[:, 0, 0:1].bool() & (breaks | blanks)[:, 1:2]
        prose = (letter[:, :-2] & blanks[:, 1:-1] & letter[:, 2:]).sum(1, keepdim=True)
        # Examine the first visible token on the next line, if present.
        follow = (breaks.cumsum(1) > 0) & ~(blanks | breaks)
        line_at = follow.long().argmax(1, keepdim=True)
        line = self.sample(k, line_at) * follow.any(1, keepdim=True)
        layout = torch.cat((contraction, prose > 0, prose > 1, before_k[:, 4:5] > 0,
                            before_k[:, 5:6] > 0, before_k[:, 18:19] > 0,
                            body[:, 9:10] > 0, body[:, 23:24] > 0,
                            body[:, 20:21] > 0, line[:, 1:2] > 0, line[:, :1] > 0,
                            breaks[:, :3].any(1, keepdim=True),
                            blanks[:, :1] & letter[:, 1:2]), 1).float()
        cues = torch.cat((2.8 * mark, 1.4 * counts.clamp_max(2), 1.7 * adjacent,
                          1.7 * (repeated & interior & first[:, :1]).float(),
                          1.2 * (~seen).float(), 1.7 * layout,
                          1.8 * k[:, 0, [0, 1, 4, 5, 6, 7, 8, 18, 24]]), 1)

        v = torch.cat((k, quotes), 2).transpose(1, 2) * 1.6
        motifs = F.gelu(torch.cat((self.pairs(F.pad(v, (0, 1))), self.grams(v)), 1)).transpose(1, 2)
        raw = torch.cat((1.5 * k[:, 0], k[:, 1], self.sample(k, at + 1) * seen,
                         0.9 * line, 0.55 * body.sqrt(), 0.5 * before_k.sqrt(),
                         motifs[:, 0], self.sample(motifs, at) * seen,
                         self.mean(motifs, before), 0.6 * motifs.mean(1)), 1)
        return self.classify(raw, cues)
""",
        ),
    ),
    "discovery.slm.member-access": (
        ReviewedBlock(
            card="ngram",
            name="component_echo_grams",
            description=(
                "Use three- and five-byte filters with separate reads at the prediction "
                "edge and at the starts of the final component and full name. Pool the "
                "last component and the current line. Count word breaks and expose the "
                "byte classes following earlier occurrences of the same name prefix."
            ),
            source="""import torch
from torch import nn
from torch.nn import functional as F


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        b = torch.arange(129)
        lo = (b >= 97) & (b <= 122)
        up = (b >= 65) & (b <= 90)
        dig = (b >= 48) & (b <= 57)
        space = (b == 32) | (b == 9)
        word = lo | up | dig | (b == 95)
        opening = (b == 40) | (b == 91) | (b == 123)
        closing = (b == 41) | (b == 93) | (b == 125)
        quote = (b == 34) | (b == 39)
        compare = (b == 60) | (b == 62) | (b == 33)
        op = (b == 43) | (b == 45) | (b == 42) | (b == 47) | (b == 37)
        kinds = torch.stack((lo, up, dig, b == 95, space, b == 10, b == 46, b == 44,
                             b == 58, b == 61, b == 40, b == 41, b == 91, b == 93,
                             b == 123, b == 125, b == 39, b == 34, b == 96, b == 92,
                             b == 35, compare, op, opening, closing, quote), 1)
        self.register_buffer('kind', kinds.float())
        self.register_buffer('word', word)
        self.register_buffer('space', space)
        self.register_buffer('letters', lo | up)
        d = kinds.size(1)
        # Keep case in syntax channels and tie alphabetic spelling across cases.
        folded = torch.where(up, b + 32, b)
        self.register_buffer('alphabet', torch.stack([folded == i for i in range(97, 123)], 1).float())
        self.letters_drop = nn.Dropout(0.18)
        # Compare the current name with earlier text entirely within this window.
        p = torch.arange(24)
        self.register_buffer('back', (p[:, None] + p[None, :] + 1).clamp_max(24))
        self.tri = nn.Conv1d(d + 26, 14, 3, padding=1)
        self.wide = nn.Conv1d(d + 26, 14, 5, padding=2)
        self.hidden = nn.Sequential(nn.Linear(7 * d + 4 + 14 + 4 * 26 + 5 * 28 + 33 + d, 48), nn.Tanh(), nn.Dropout(0.25))
        self.readout = nn.Linear(48 + 33 + d, 2)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def classify(self, raw, signals):
        h = self.hidden(torch.cat((raw, signals), 1))
        y = self.readout(torch.cat((h, signals), 1))
        return 3.1 * torch.tanh(y / 3.1)

    def sample(self, v, i):
        valid = (i >= 0) & (i < v.size(1))
        pos = i.clamp(0, v.size(1) - 1)
        picked = v.gather(1, pos.unsqueeze(-1).expand(-1, -1, v.size(2)))
        return (picked * valid.unsqueeze(-1)).flatten(1)

    def mean(self, v, mask):
        w = mask.float()
        return (v * w.unsqueeze(2)).sum(1) / w.sum(1, keepdim=True).clamp_min(1)

    def forward(self, x):
        s = x.flip(1)
        k, a = self.kind[s], self.alphabet[s]
        pos = torch.arange(s.size(1), device=x.device).view(1, -1)
        names, blanks = self.word[s], self.space[s]
        mask = names.long().cumprod(1).bool()
        n = mask.sum(1, keepdim=True)
        part = (names & s.ne(95)).long().cumprod(1).bool()
        m = part.sum(1, keepdim=True)
        # Stop at the next nonblank, without crossing a line break.
        edge = (mask | blanks).long().cumprod(1).sum(1, keepdim=True)
        first = self.sample(k, n - 1)
        prev = self.sample(k, edge)
        sep = self.sample(k, n)
        context = self.sample(k, edge + 1)
        left_line = s.ne(10).long().cumprod(1).bool()
        hist = k.sum(1)
        local = (k * (left_line & ~mask).unsqueeze(2)).sum(1)
        shape = (k[:, :, :4] * mask.unsqueeze(2)).sum(1)
        spread = F.one_hot(n.flatten().clamp_max(13), 14).float()
        # Separate line-internal word breaks from leading indentation.
        letters = self.letters[s] & left_line
        words = (letters[:, :-2] & blanks[:, 1:-1] & letters[:, 2:]).sum(1, keepdim=True)
        repeated_break = (s[:, :-1].eq(10) & s[:, 1:].eq(10)).any(1, keepdim=True)
        inside = torch.cat((n == 0, n == 1, n == 2, n >= 8, m < n, m == 1,
                            first[:, 3:4].bool(), first[:, 1:2].bool(), first[:, 2:3].bool(),
                            (n == 1) & k[:, 0, :1].bool(),
                            (n == 1) & k[:, 0, 1:2].bool(),
                            k[:, 0, 24:25].bool(), k[:, 0, 18:19].bool(),
                            s[:, :1].eq(46) & names[:, 1:2],
                            s[:, :1].eq(46) & blanks[:, 1:2]), 1)
        line_info = torch.cat((edge > n, edge > n + 1, prev[:, 5:6].bool(),
                               prev[:, 6:7].bool(), prev[:, 7:8].bool(),
                               prev[:, 9:10].bool(), prev[:, :2].sum(1, keepdim=True).gt(0),
                               local[:, 3:4].gt(0), local[:, 6:7].gt(0), local[:, 7:8].gt(0),
                               local[:, 9:10].gt(0), local[:, 18:19].gt(0),
                               repeated_break, repeated_break & prev[:, 5:6].bool(),
                               words >= 1, words >= 2, words >= 3,
                               (words >= 2) & local[:, 3:4].eq(0)), 1)
        # A previous token starting with the same bytes can reveal its continuation.
        aligned = F.pad(s, (0, 1), value=-1)[:, self.back]
        matching = (aligned.eq(s.unsqueeze(1)) | ~mask.unsqueeze(1)).all(2)
        starts = ~self.word[F.pad(s, (0, 1)).gather(1, (pos + n + 1).clamp_max(24))]
        eligible = (pos >= n) & matching & starts & n.gt(0)
        echoes = (k * eligible.unsqueeze(-1)).amax(1)
        cues = torch.cat((1.7 * inside.float(), 1.6 * line_info.float(), 2.0 * echoes), 1)
        spell = torch.cat((a[:, 0], self.sample(a, n - 1), self.mean(a, mask), self.mean(a, part)), 1)
        base = torch.cat((1.4 * k[:, 0], 0.8 * k[:, 1], 1.0 * first, 1.0 * sep, 1.2 * prev,
                          0.5 * hist.sqrt(), 0.65 * local.sqrt(), 0.75 * shape.sqrt(),
                          1.7 * spread, 1.2 * self.letters_drop(spell)), 1)
        z = torch.cat((1.5 * k, 1.9 * self.letters_drop(a)), 2).transpose(1, 2)
        motifs = F.gelu(torch.cat((self.tri(z), self.wide(z)), 1)).transpose(1, 2)
        raw = torch.cat((base, motifs[:, 0], self.sample(motifs, m - 1),
                         self.sample(motifs, n - 1), self.mean(motifs, part),
                         self.mean(motifs, left_line)), 1)
        return self.classify(raw, cues)
""",
        ),
        ReviewedBlock(
            card="relative",
            name="relative_component_reads",
            description=(
                "Query the prediction edge, component boundary, name boundary and "
                "preceding nonblank using content and signed relative key vectors. Give "
                "nearby bytes a smooth initial preference. A second masked read of the "
                "name-boundary scores pools continuations of earlier matching prefixes in "
                "the same window."
            ),
            source="""import torch
from torch import nn
from torch.nn import functional as F


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        b = torch.arange(129)
        lo = (b >= 97) & (b <= 122)
        up = (b >= 65) & (b <= 90)
        dig = (b >= 48) & (b <= 57)
        space = (b == 32) | (b == 9)
        word = lo | up | dig | (b == 95)
        opening = (b == 40) | (b == 91) | (b == 123)
        closing = (b == 41) | (b == 93) | (b == 125)
        quote = (b == 34) | (b == 39)
        compare = (b == 60) | (b == 62) | (b == 33)
        op = (b == 43) | (b == 45) | (b == 42) | (b == 47) | (b == 37)
        kinds = torch.stack((lo, up, dig, b == 95, space, b == 10, b == 46, b == 44,
                             b == 58, b == 61, b == 40, b == 41, b == 91, b == 93,
                             b == 123, b == 125, b == 39, b == 34, b == 96, b == 92,
                             b == 35, compare, op, opening, closing, quote), 1)
        self.register_buffer('kind', kinds.float())
        self.register_buffer('word', word)
        self.register_buffer('space', space)
        self.register_buffer('letters', lo | up)
        d = kinds.size(1)
        # Keep case in syntax channels and tie alphabetic spelling across cases.
        folded = torch.where(up, b + 32, b)
        self.register_buffer('alphabet', torch.stack([folded == i for i in range(97, 123)], 1).float())
        self.letters_drop = nn.Dropout(0.18)
        # Compare the current name with earlier text entirely within this window.
        p = torch.arange(24)
        self.register_buffer('back', (p[:, None] + p[None, :] + 1).clamp_max(24))
        # Query-dependent relative keys at signed byte offsets.
        self.query = nn.Linear(d + 26, 16)
        self.key = nn.Linear(d + 26, 16)
        self.offset = nn.Embedding(49, 16)
        self.bias = nn.Parameter(torch.zeros(49))
        self.hidden = nn.Sequential(nn.Linear(7 * d + 4 + 14 + 4 * 26 + 4 * (d + 26) + 33 + d, 48), nn.Tanh(), nn.Dropout(0.25))
        self.readout = nn.Linear(48 + 33 + d, 2)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def classify(self, raw, signals):
        h = self.hidden(torch.cat((raw, signals), 1))
        y = self.readout(torch.cat((h, signals), 1))
        return 3.1 * torch.tanh(y / 3.1)

    def sample(self, v, i):
        valid = (i >= 0) & (i < v.size(1))
        pos = i.clamp(0, v.size(1) - 1)
        picked = v.gather(1, pos.unsqueeze(-1).expand(-1, -1, v.size(2)))
        return (picked * valid.unsqueeze(-1)).flatten(1)

    def mean(self, v, mask):
        w = mask.float()
        return (v * w.unsqueeze(2)).sum(1) / w.sum(1, keepdim=True).clamp_min(1)

    def forward(self, x):
        s = x.flip(1)
        k, a = self.kind[s], self.alphabet[s]
        pos = torch.arange(s.size(1), device=x.device).view(1, -1)
        names, blanks = self.word[s], self.space[s]
        mask = names.long().cumprod(1).bool()
        n = mask.sum(1, keepdim=True)
        part = (names & s.ne(95)).long().cumprod(1).bool()
        m = part.sum(1, keepdim=True)
        # Stop at the next nonblank, without crossing a line break.
        edge = (mask | blanks).long().cumprod(1).sum(1, keepdim=True)
        first = self.sample(k, n - 1)
        prev = self.sample(k, edge)
        sep = self.sample(k, n)
        context = self.sample(k, edge + 1)
        left_line = s.ne(10).long().cumprod(1).bool()
        hist = k.sum(1)
        local = (k * (left_line & ~mask).unsqueeze(2)).sum(1)
        shape = (k[:, :, :4] * mask.unsqueeze(2)).sum(1)
        spread = F.one_hot(n.flatten().clamp_max(13), 14).float()
        # Separate line-internal word breaks from leading indentation.
        letters = self.letters[s] & left_line
        words = (letters[:, :-2] & blanks[:, 1:-1] & letters[:, 2:]).sum(1, keepdim=True)
        repeated_break = (s[:, :-1].eq(10) & s[:, 1:].eq(10)).any(1, keepdim=True)
        inside = torch.cat((n == 0, n == 1, n == 2, n >= 8, m < n, m == 1,
                            first[:, 3:4].bool(), first[:, 1:2].bool(), first[:, 2:3].bool(),
                            (n == 1) & k[:, 0, :1].bool(),
                            (n == 1) & k[:, 0, 1:2].bool(),
                            k[:, 0, 24:25].bool(), k[:, 0, 18:19].bool(),
                            s[:, :1].eq(46) & names[:, 1:2],
                            s[:, :1].eq(46) & blanks[:, 1:2]), 1)
        line_info = torch.cat((edge > n, edge > n + 1, prev[:, 5:6].bool(),
                               prev[:, 6:7].bool(), prev[:, 7:8].bool(),
                               prev[:, 9:10].bool(), prev[:, :2].sum(1, keepdim=True).gt(0),
                               local[:, 3:4].gt(0), local[:, 6:7].gt(0), local[:, 7:8].gt(0),
                               local[:, 9:10].gt(0), local[:, 18:19].gt(0),
                               repeated_break, repeated_break & prev[:, 5:6].bool(),
                               words >= 1, words >= 2, words >= 3,
                               (words >= 2) & local[:, 3:4].eq(0)), 1)
        # A previous token starting with the same bytes can reveal its continuation.
        aligned = F.pad(s, (0, 1), value=-1)[:, self.back]
        matching = (aligned.eq(s.unsqueeze(1)) | ~mask.unsqueeze(1)).all(2)
        starts = ~self.word[F.pad(s, (0, 1)).gather(1, (pos + n + 1).clamp_max(24))]
        eligible = (pos >= n) & matching & starts & n.gt(0)
        # Anchor attention to shifting component, name and punctuation boundaries.
        anchors = torch.cat((torch.zeros_like(n), m, n, edge), 1)
        delta = pos.unsqueeze(1) - anchors.unsqueeze(-1)
        z = torch.cat((1.6 * k, 1.7 * self.letters_drop(a)), 2)
        q = self.query(self.sample(z, anchors).reshape(x.size(0), 4, -1))
        keys = self.key(z).unsqueeze(1) + self.offset(delta + 24)
        scores = (q.unsqueeze(2) * keys).sum(3) / 4 + self.bias[delta + 24]
        scores = scores - 1.35 * torch.log1p(delta.abs().float())
        summaries = torch.bmm(scores.softmax(2), z).flatten(1)
        # A separate masked read is empty when no earlier occurrence matches.
        selected = scores[:, 2].masked_fill(~eligible, -1e4).softmax(1) * eligible
        echoes = (k * selected.unsqueeze(-1)).sum(1)
        cues = torch.cat((1.7 * inside.float(), 1.6 * line_info.float(), 2.0 * echoes), 1)
        spell = torch.cat((a[:, 0], self.sample(a, n - 1), self.mean(a, mask), self.mean(a, part)), 1)
        base = torch.cat((1.4 * k[:, 0], 0.8 * k[:, 1], 1.0 * first, 1.0 * sep, 1.2 * prev,
                          0.5 * hist.sqrt(), 0.65 * local.sqrt(), 0.75 * shape.sqrt(),
                          1.7 * spread, 1.2 * self.letters_drop(spell)), 1)
        raw = torch.cat((base, summaries), 1)
        return self.classify(raw, cues)
""",
        ),
    ),
    "discovery.slm.operator-end": (
        ReviewedBlock(
            card="ngram",
            name="argument_sibling_filters",
            description=(
                "Use two- and four-byte convolutions at the suffix and the delimiter "
                "preceding a name. Parse the previous identifier as a potential caller or "
                "preceding argument. Compare the two names by capitalization, repeated "
                "beginnings, complete matches and identifier shape. Keep terminal spaces "
                "separate from indentation."
            ),
            source="""import torch
from torch import nn
from torch.nn import functional as F

class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        b = torch.arange(129)
        lo = (b >= 97) & (b <= 122)
        up = (b >= 65) & (b <= 90)
        dig = (b >= 48) & (b <= 57)
        blank = (b == 32) | (b == 9)
        arith = (b == 43) | (b == 45) | (b == 42) | (b == 47) | (b == 37) | (b == 38) | (b == 124)
        comp = (b == 60) | (b == 62) | (b == 33) | (b == 126)
        k = torch.stack((lo, up, dig, b == 95, blank, b == 10, b == 46, b == 44, b == 58, b == 61,
                         b == 40, b == 41, (b == 91) | (b == 123), (b == 93) | (b == 125),
                         b == 34, b == 39, b == 96, b == 35, comp, arith, b == 92, b == 45), 1)
        self.register_buffer('kinds', k.float())
        self.register_buffer('blank', blank)
        self.register_buffer('name', lo | up | dig | (b == 95))
        self.register_buffer('letters', lo | up)
        self.short = nn.Conv1d(22, 8, 2)
        self.longer = nn.Conv1d(22, 8, 4)
        self.hidden = nn.Sequential(nn.Dropout(0.06), nn.Linear(199, 48), nn.Tanh(), nn.Dropout(0.26))
        self.readout = nn.Linear(48 + 13, 2)

    def at(self, v, indices):
        t = indices.clamp(0, v.size(1) - 1).long()
        a = v.gather(1, t.unsqueeze(2).expand(-1, -1, v.size(2)))
        return (a * (indices < v.size(1)).unsqueeze(2)).flatten(1)

    def encode(self, k):
        z = 2.0 * k.transpose(1, 2)
        u = self.short(F.pad(z, (0, 1)))
        v = self.longer(F.pad(z, (0, 3)))
        return torch.cat((u, v), 1).transpose(1, 2).tanh()

    def forward(self, x):
        s = x.long().flip(1)
        k = self.kinds[s]
        p = torch.arange(24, device=s.device)[None, :]
        name = self.name[s]
        blank = self.blank[s]
        run = name.long().cumprod(1)
        length = run.sum(1, keepdim=True)
        present = length > 0
        start = (length - 1).clamp_min(0)
        # Skip blanks, without crossing line breaks or consuming another word.
        dest = ((p < length) | blank).long().cumprod(1).sum(1, keepdim=True)
        intro = self.at(k, dest)
        left = ((p <= dest) | name).long().cumprod(1).sum(1, keepdim=True)
        previous = ((p > dest) & (p < left)).float()
        span = previous.sum(1, keepdim=True)
        other = (left - 1).clamp_min(0)
        first = self.at(k[:, :, :4], start)
        first_prev = self.at(k[:, :, :4], other)
        shape = (k[:, :, :4] * run.unsqueeze(2)).sum(1)
        prev_shape = (k[:, :, :4] * previous.unsqueeze(2)).sum(1)
        line = (s != 10).long().cumprod(1)
        context = (k * line.unsqueeze(2)).sum(1)
        # The two names may have a common beginning even with unrelated suffixes.
        a = s.gather(1, start)
        b = s.gather(1, other)
        shared = (a == b) & (length >= 2) & (span >= 2)
        pair = shared & (s.gather(1, (start-1).clamp_min(0)) == s.gather(1, (other-1).clamp_min(0)))
        i = p.unsqueeze(2) + p.unsqueeze(1)
        equal = (s[:, i[0].clamp_max(23)] == s.unsqueeze(1)) | ~run.unsqueeze(1).bool()
        boundary = F.pad(~name, (0,1), value=True).gather(1, (p+length).clamp_max(24))
        repeated = (equal.all(2) & (p > length) & (p + length <= 24) & boundary &
                    F.pad(~name[:, :-1], (1,0), value=True)).any(1, keepdim=True) & present
        cap = prev_shape[:, 1:2] > 0
        comma = (intro[:, 7:8] > 0) & present
        opened = (intro[:, 10:11] > 0) & present
        assign = context[:, 9:10] > 0
        blank_run = blank.long().cumprod(1).sum(1, keepdim=True)
        own = present & ((dest == 24) | (intro[:, 5:6] > 0))
        simple = (length == 1)
        inline = (blank_run == 1)
        ops = (k[:, 0, 18:20].sum(1, keepdim=True) + k[:, 0, 9:10]) > 0
        delimiter = (k[:, 0, 10:17].sum(1, keepdim=True) > 0)
        plain = (shape[:, 0:1] == length) & present
        form = torch.cat((present, simple, length == 2, length >= 4, length >= 8, plain,
                          shape[:, 1:2] > 0, shape[:, 2:3] > 0, shape[:, 3:4] > 0,
                          (dest-length) == 1, (dest-length) > 1, own, inline, blank_run >= 2,
                          ops, delimiter, assign, context[:, 8:9] > 0, context[:, 7:8] > 1,
                          context[:, 10:11] > context[:, 11:12], line.sum(1, keepdim=True) < 24), 1).float()
        roles = torch.cat((opened, comma, opened & cap, opened & ~cap, opened & simple,
                           comma & assign, comma & simple, comma & pair, comma & plain, comma & cap,
                           comma & (context[:, 8:9] > 0),
                           shared, pair, repeated, cap, span == 1, prev_shape[:, 3:4] > 0,
                           (shape[:, 3:4] > 0) & (prev_shape[:, 3:4] > 0)), 1).float()
        g = self.encode(k)
        mean = (g * run.unsqueeze(2)).sum(1) / length.clamp_min(1)
        features = torch.cat((3.25 * k[:, 0], 1.5 * k[:, 1] * blank[:, :1],
                              3.0 * intro * present, 1.25 * self.at(k, dest+1) * present,
                              1.2 * first, 1.0 * first_prev * present, 2.1 * form, 1.9 * roles,
                              0.7 * g[:, 0], 0.9 * self.at(g, dest), 0.75 * mean,
                              0.65 * self.at(g, other) * (span > 0)), 1)
        skip = torch.cat((2.7 * form[:, [1,11,12,13,14,15]], 2.2 * roles[:, [0,1,2,5,7,13]],
                          2.0 * k[:, 0, 2:3]), 1)
        delta = self.readout(torch.cat((self.hidden(features), skip), 1))
        return 4.0 * torch.tanh(delta * 0.25)
""",
        ),
    ),
}
