// Runs the compiled model on five cards.
//
// The host does no model arithmetic. It starts programs, waits for them, passes the engines' shares between the cards,
// reads the word's embedding and its 16 n-gram rows, and compares numbers: the eight largest of 256 router values and
// the largest scores. One thread can serve all cards, or every card gets a thread of its own.
#define _GNU_SOURCE
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

enum {
  LAYERS = 40,
  CARDS = 5,
  STREAM_CARDS = 4,       // the fifth card holds no slice of the streams
  ENGINES = 10,
  HIDDEN = 2048,
  SLICE = 256,            // columns of a stream per engine
  SHARE = 1280,           // values one engine contributes to a mixing
  NGRAM_SHARE = 576,
  HEAD_ROWS = 24832,      // words per engine
  WORDS = ENGINES * HEAD_ROWS,
  END_OF_TEXT = 248044,
  GROUP = 16,             // tokens between two updates of the attention state
  POSITION_BYTES = 224,   // seven instructions of 32 bytes
  TIMES = 16,             // values per step in the time table
  WAIT_US = 3000000,
};

// Program addresses are in units of 8 bytes, everything else in bytes. [2] = the two engines of a card.
typedef struct {
  uint64_t jobs_memory[2][9];  // expert programs for 0..8 jobs; the 128 bytes in front hold the router values
  uint32_t mix1_share[2], mix1_sum[2], attention1[2][32], attention2[2][GROUP], attention_out[2], mix2_sum[2], finish[2],
      group[2], router[2], shared[2], jobs[2][9];
} Layer;

typedef struct {
  int32_t user, c2h, h2c;  // file descriptors: registers, card to host, host to card
  int32_t first;           // number of the card's first engine, 0..8
  uint64_t start_register[2], status_register[2];
  uint64_t share1, mixed1, heads, share2, mixed2, routed, experts, inbox, ngram, scores;  // buffers both engines use
  uint64_t streams[2], rows[2], position_memory[2];
  const uint8_t *job_bytes[2];  // [layer][job][expert][32]: instruction "job register = address of the expert's block"
  uint32_t position[2], ngram1[2], ngram2[2][GROUP], last_share[2], last_sum[2], head[2];
  Layer layer[LAYERS];
} Card;

typedef struct {
  Card *card;
  int32_t threads, core[CARDS];  // core -1 = not pinned
  const uint16_t *embedding;
  const int32_t *table;  // file descriptors of the n-gram shards
  int64_t shard_rows;
  const int64_t *multipliers, *table_sizes, *table_offsets;
  const uint8_t *position_bytes;  // [position][POSITION_BYTES]
  uint16_t lowest;                // BF16 value of an empty softmax lane
} Model;

// Called after every step with the four best words (0 if no scores were asked for); returns the next word, -1 = stop
typedef int (*Next)(int position, const int *words, const float *scores);

// The engines' values on their way between the cards
static struct {
  uint16_t shares[8][SHARE], hidden[HIDDEN], heads[2 * HIDDEN], router[256], experts[ENGINES][HIDDEN];
  uint16_t ngram[8][NGRAM_SHARE], embedding[HIDDEN], rows[HIDDEN], scores[WORDS];
} host __attribute__((aligned(4096)));

static volatile int error, turn, arrived, stopped;
static int threads;

static double now_us(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec * 1e6 + t.tv_nsec * 1e-3;
}

static void fail(int code) { __sync_bool_compare_and_swap(&error, 0, code); }

static void meet(void) {  // all threads wait for each other
  if (threads == 1) return;
  int t = turn;
  if (__sync_add_and_fetch(&arrived, 1) == threads) {
    arrived = 0;
    __sync_synchronize();
    turn = t + 1;
  } else {
    for (int i = 0; turn == t && !error; i++) {
      if (i > 2000) sched_yield();
      else __builtin_ia32_pause();
    }
  }
}

// ---------------------------------------------------------------- one card

static void start(Card *c, const uint32_t program[2]) {
  for (int k = 0; k < 2; k++)
    if (pwrite(c->user, program + k, 4, c->start_register[k]) != 4) fail(1);
}

static void wait_ready(Card *c) {
  double begin = now_us();
  for (int k = 0; k < 2; k++) {
    uint8_t status[4];
    do {
      if (pread(c->user, status, 4, c->status_register[k]) != 4 || now_us() - begin > WAIT_US) {
        fail(100 + c->first);
        return;
      }
    } while (status[1] & 1);  // bit 8: busy
  }
}

static void from_card(Card *c, void *to, uint64_t address, size_t n) {
  if (pread(c->c2h, to, n, address) != (ssize_t)n) fail(2);
}

static void to_card(Card *c, const void *from, uint64_t address, size_t n) {
  if (pwrite(c->h2c, from, n, address) != (ssize_t)n) fail(3);
}

static void start_part(Card *c, uint32_t programs[2][GROUP], int n) {
  uint32_t p[2] = {programs[0][n], programs[1][n]};
  start(c, p);
}

// Own shares of the card's two engines
static void read_shares(Card *c, uint64_t from) {
  from_card(c, host.shares[c->first], from + sizeof host.shares[0] * c->first, 2 * sizeof host.shares[0]);
}

static void read_hidden(Card *c, uint64_t from) {
  from_card(c, host.hidden + SLICE * c->first, from + 2 * SLICE * c->first, 4 * SLICE);
}

// ---------------------------------------------------------------- comparisons and table look-ups

static float from_bf16(uint16_t v) {
  uint32_t bits = (uint32_t)v << 16;
  float x;
  memcpy(&x, &bits, 4);
  return x;
}

static void pick_experts(int top[8]) {
  uint8_t used[256] = {0};
  float value[256];
  for (int e = 0; e < 256; e++) value[e] = from_bf16(host.router[e]);
  for (int i = 0; i < 8; i++) {
    int best = -1;
    for (int e = 0; e < 256; e++)
      if (!used[e] && (best < 0 || value[e] > value[best])) best = e;
    used[best] = 1;
    top[i] = best;
  }
}

// An expert has blocks on eight of the ten engines.
static int has_block(int engine, int expert) { return (engine - expert + 260) % ENGINES < 8; }

// Tells both engines their jobs: router values (own experts first) and the instructions that load the blocks' addresses.
static void write_jobs(Card *c, int l, const int top[8], uint16_t lowest, uint32_t program[2]) {
  Layer *layer = &c->layer[l];
  for (int k = 0; k < 2; k++) {
    uint8_t message[128 + 8 * 32];
    uint16_t *values = (uint16_t *)message;
    int jobs = 0, engine = c->first + k;
    for (int i = 0; i < 64; i++) values[i] = lowest;
    for (int i = 0; i < 8; i++)
      if (has_block(engine, top[i])) {
        memcpy(message + 128 + 32 * jobs, c->job_bytes[k] + 32 * ((size_t)256 * (8 * l + jobs) + top[i]), 32);
        values[jobs++] = host.router[top[i]];
      }
    for (int i = 0, lane = jobs; i < 8; i++)
      if (!has_block(engine, top[i])) values[lane++] = host.router[top[i]];
    to_card(c, message, layer->jobs_memory[k][jobs] - 128, 128 + 32 * jobs);
    program[k] = layer->jobs[k][jobs];
  }
}

static void look_up(const Model *m, const int32_t *words, int i) {
  memcpy(host.embedding, m->embedding + (size_t)HIDDEN * words[i], sizeof host.embedding);
  int64_t t0 = words[i], t1 = i > 0 ? words[i - 1] : END_OF_TEXT, t2 = i > 1 ? words[i - 2] : END_OF_TEXT;
  if (t1 == END_OF_TEXT) t2 = END_OF_TEXT;
  int64_t two = (t0 * m->multipliers[0]) ^ (t1 * m->multipliers[1]), three = two ^ (t2 * m->multipliers[2]);
  int file[16];
  off_t at[16];
  for (int j = 0; j < 16; j++) {  // announce all 16 reads first, so the disk works on them together
    int64_t row = (j < 8 ? two : three) % m->table_sizes[j] + m->table_offsets[j];
    file[j] = m->table[row / m->shard_rows];
    at[j] = row % m->shard_rows * 256;
    posix_fadvise(file[j], at[j], 256, POSIX_FADV_WILLNEED);
  }
  for (int j = 0; j < 16; j++)
    if (pread(file[j], host.rows + 128 * j, 256, at[j]) != 256) fail(4);
}

// The order of BF16 numbers is the order of their bits, once negative numbers are turned around.
static void best_words(int word[4], float score[4]) {
  int16_t best[4] = {-32768, -32768, -32768, -32768};
  for (int v = 0; v < WORDS; v++) {
    int16_t s = (int16_t)host.scores[v];
    if (s < 0) s = (int16_t)(-(s & 0x7fff));
    if (s <= best[3]) continue;
    int q = 3;
    for (; q > 0 && s > best[q - 1]; q--) {
      best[q] = best[q - 1];
      word[q] = word[q - 1];
    }
    best[q] = s;
    word[q] = v;
  }
  for (int q = 0; q < 4; q++) score[q] = from_bf16(host.scores[word[q]]);
}

// ---------------------------------------------------------------- the model

typedef struct {
  Model *model;
  int id;
  int32_t *words;
  int given, steps, first;
  const uint8_t *want;
  uint16_t *scores;
  double *times;
  Next next;
} Job;

// Columns of the time table: 0..2 of the first thread in us, then its best word and the whole step in us
enum { COMPUTE, TRANSFER, THREADS, BEST_WORD = 8, STEP = 9 };

typedef struct {
  double *row, since;
} Clock;

static void book(Clock *t, int column) {
  double z = now_us();
  if (t->row) t->row[column] += z - t->since;
  t->since = z;
}

#define EACH(c, end) for (Card *c = begin; c < (end); c++)
#define MEET() do { book(&t, TRANSFER); meet(); book(&t, THREADS); if (error) return 0; } while (0)

static void *serve(void *argument) {
  Job *job = argument;
  Model *m = job->model;
  const int id = job->id;
  Card *begin = m->card + CARDS * id / threads, *all = m->card + CARDS * (id + 1) / threads;
  Card *streams = all > m->card + STREAM_CARDS ? m->card + STREAM_CARDS : all;
  if (m->core[id] >= 0) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(m->core[id], &set);
    pthread_setaffinity_np(pthread_self(), sizeof set, &set);
  }

  for (int step = 0; step < job->steps; step++) {
    const int i = job->first + step, n = i % GROUP;
    const int want = !job->want || job->want[step] || step >= job->given - 1;
    double *row = id ? 0 : job->times + TIMES * step;
    Clock t = {row, now_us()};
    const double step_begin = t.since;
    int word[4] = {0};
    float score[4];
    if (!id && !stopped) look_up(m, job->words, i);
    MEET();
    if (stopped) return 0;

    // the word and its table rows; the four streams start equal
    EACH(c, streams) {
      uint16_t x[2][4 * SLICE];
      for (int k = 0; k < 2; k++)
        for (int s = 0; s < 4; s++) memcpy(x[k] + SLICE * s, host.embedding + SLICE * (c->first + k), 2 * SLICE);
      for (int k = 0; k < 2; k++) {
        to_card(c, x[k], c->streams[k], sizeof x[k]);
        to_card(c, host.rows, c->rows[k], sizeof host.rows);
        to_card(c, m->position_bytes + (size_t)POSITION_BYTES * i, c->position_memory[k], POSITION_BYTES);
      }
      start(c, c->position);
    }
    EACH(c, streams) wait_ready(c);

    for (int l = 0; l < LAYERS; l++) {
      if (l == 1) {  // n-gram block
        EACH(c, streams) start(c, c->ngram1);
        EACH(c, streams) {
          wait_ready(c);
          from_card(c, host.ngram[c->first], c->ngram + sizeof host.ngram[0] * c->first, 2 * sizeof host.ngram[0]);
        }
        MEET();
        EACH(c, streams) {
          to_card(c, host.ngram, c->ngram, sizeof host.ngram);
          start_part(c, c->ngram2, n);
        }
        EACH(c, streams) wait_ready(c);
      }

      // first mixing
      EACH(c, streams) start(c, c->layer[l].mix1_share);
      book(&t, TRANSFER);
      EACH(c, streams) {
        wait_ready(c);
        book(&t, COMPUTE);
        read_shares(c, c->share1);
      }
      MEET();
      EACH(c, streams) {
        to_card(c, host.shares, c->share1, sizeof host.shares);
        start(c, c->layer[l].mix1_sum);
      }
      book(&t, TRANSFER);
      EACH(c, streams) {
        wait_ready(c);
        book(&t, COMPUTE);
        read_hidden(c, c->mixed1);
      }

      // attention; every fourth layer is a full one, in two parts
      MEET();
      const int full = l % 4 == 3;
      EACH(c, streams) {
        Layer *layer = &c->layer[l];
        to_card(c, host.hidden, c->mixed1, sizeof host.hidden);
        if (full) {
          uint32_t p[2] = {layer->attention1[0][i / 64], layer->attention1[1][i / 64]};
          start(c, p);
        } else {
          start_part(c, layer->attention2, n);
        }
      }
      book(&t, TRANSFER);
      if (full)
        EACH(c, streams) {
          wait_ready(c);
          start_part(c, c->layer[l].attention2, n);
        }
      EACH(c, streams) {
        wait_ready(c);
        book(&t, COMPUTE);
        from_card(c, host.heads + 2 * SLICE * c->first, c->heads + 4 * SLICE * c->first, 8 * SLICE);
        if (n == GROUP - 1) start(c, c->layer[l].group);  // runs while the values travel
      }

      // output matrix and second mixing
      MEET();
      EACH(c, streams) {
        to_card(c, host.heads, c->heads, sizeof host.heads);
        if (n == GROUP - 1) wait_ready(c);
        start(c, c->layer[l].attention_out);
      }
      book(&t, TRANSFER);
      EACH(c, streams) {
        wait_ready(c);
        book(&t, COMPUTE);
        read_shares(c, c->share2);
      }
      MEET();
      EACH(c, streams) {
        to_card(c, host.shares, c->share2, sizeof host.shares);
        start(c, c->layer[l].mix2_sum);
      }
      book(&t, TRANSFER);
      EACH(c, streams) {
        wait_ready(c);
        book(&t, COMPUTE);
        read_hidden(c, c->mixed2);
      }

      // router; the shared expert runs while the host picks
      MEET();
      EACH(c, all) {
        to_card(c, host.hidden, c->mixed2, sizeof host.hidden);
        if (c->first < 2 * STREAM_CARDS) start(c, c->layer[l].router);
      }
      book(&t, TRANSFER);
      EACH(c, streams) {
        wait_ready(c);
        book(&t, COMPUTE);
        start(c, c->layer[l].shared);
        from_card(c, host.router + 32 * c->first, c->routed, 128);
      }

      // experts, on all ten engines
      MEET();
      int top[8];
      uint32_t program[CARDS][2];
      pick_experts(top);
      EACH(c, all) write_jobs(c, l, top, m->lowest, program[c - m->card]);
      book(&t, TRANSFER);
      EACH(c, all) {
        if (c->first < 2 * STREAM_CARDS) wait_ready(c);
        start(c, program[c - m->card]);
      }
      EACH(c, all) {
        wait_ready(c);
        book(&t, COMPUTE);
        from_card(c, host.experts[c->first], c->experts, 2 * sizeof host.experts[0]);
      }
      MEET();
      EACH(c, streams) {  // the card's two slices of the other eight engines' sums
        uint16_t others[8][2 * SLICE];
        int q = 0;
        for (int e = 0; e < ENGINES; e++)
          if (e < c->first || e > c->first + 1) memcpy(others[q++], host.experts[e] + SLICE * c->first, 4 * SLICE);
        to_card(c, others, c->inbox, sizeof others);
        start(c, c->layer[l].finish);
      }
      book(&t, TRANSFER);
      EACH(c, streams) wait_ready(c);
      book(&t, COMPUTE);
      if (error) return 0;
    }

    if (want) {  // last mixing, scores of all words
      EACH(c, streams) start(c, c->last_share);
      EACH(c, streams) {
        wait_ready(c);
        read_shares(c, c->share1);
      }
      MEET();
      EACH(c, streams) {
        to_card(c, host.shares, c->share1, sizeof host.shares);
        start(c, c->last_sum);
      }
      EACH(c, streams) {
        wait_ready(c);
        read_hidden(c, c->mixed1);
      }
      MEET();
      EACH(c, all) {
        to_card(c, host.hidden, c->mixed1, sizeof host.hidden);
        start(c, c->head);
      }
      book(&t, TRANSFER);
      EACH(c, all) {
        wait_ready(c);
        book(&t, COMPUTE);
        from_card(c, host.scores + HEAD_ROWS * c->first, c->scores, 4 * HEAD_ROWS);
      }
      MEET();
      if (!id) {
        best_words(word, score);
        if (step >= job->given - 1 && step + 1 < job->steps) job->words[i + 1] = word[0];
        row[BEST_WORD] = word[0];
        if (job->scores) memcpy(job->scores + (size_t)WORDS * step, host.scores, sizeof host.scores);
      }
      meet();
    }
    if (!id) {
      row[STEP] = now_us() - step_begin;
      if (job->next) {
        int w = job->next(i, want ? word : 0, score);
        if (w < 0) stopped = 1;
        else if (step >= job->given - 1) job->words[i + 1] = w;
      }
    }
  }
  return 0;
}

// words: token numbers from position 0. `steps` tokens are processed from position `first`; the first `given` of them are
// read from `words`, later ones are the model's own. want[step] = compute scores (null = always). scores and next may be
// null. times: [steps][TIMES]. Returns 0, or the code of the first error.
int run(Model *m, int32_t *words, int first, int given, int steps, const uint8_t *want, uint16_t *scores, double *times,
        Next next) {
  pthread_t thread[CARDS];
  Job job[CARDS];
  error = turn = arrived = stopped = 0;
  threads = m->threads;
  for (int i = 0; i < threads; i++) {
    job[i] = (Job){m, i, words, given, steps, first, want, scores, times, next};
    pthread_create(thread + i, 0, serve, job + i);
  }
  for (int i = 0; i < threads; i++) pthread_join(thread[i], 0);
  return error;
}

int card_size(void) { return sizeof(Card); }
int model_size(void) { return sizeof(Model); }
