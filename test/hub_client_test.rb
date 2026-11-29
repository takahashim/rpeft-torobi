# frozen_string_literal: true

require "socket"
require_relative "test_helper"

# `Hub::Client` over a real `Net::HTTP`, to a server in this process: the fake client of the Hub
# test cannot show what `Net::HTTP` itself does with a request.
class HubClientTest < Minitest::Test
  # One request per connection, answered from a table of path => [status, headers, body].
  class MiniServer
    attr_reader :port, :requests

    def initialize(routes)
      @routes = routes
      @requests = []
      @server = TCPServer.new("127.0.0.1", 0)
      @port = @server.addr[1]
      @thread = Thread.new { loop { handle(@server.accept) } }
    end

    def stop
      @thread.kill
      @server.close
    end

    private

    def handle(socket)
      line = socket.gets.to_s
      headers = {}
      while (header = socket.gets) && header != "\r\n"
        name, value = header.chomp.split(": ", 2)
        headers[name.downcase] = value
      end
      method, path = line.split
      @requests << { method:, path:, headers: }
      status, extra, body = @routes.fetch(path) { [404, {}, "not found"] }
      body = "" if method == "HEAD"
      lines = ["HTTP/1.1 #{status} X", "Content-Length: #{body.bytesize}", "Connection: close"]
      extra.each { |k, v| lines << "#{k}: #{v}" }
      socket.write("#{lines.join("\r\n")}\r\n\r\n#{body}")
    ensure
      socket.close
    end
  end

  def setup
    super
    @client = RPEFT::Torobi::Hub::Client.new
    @servers = []
  end

  def teardown
    @servers.each(&:stop)
    super
  end

  def serve(routes) = MiniServer.new(routes).tap { |server| @servers << server }

  def test_head_does_not_follow_a_redirect_and_lowercases_the_headers
    server = serve("/f" => [302, { "Location" => "/elsewhere", "X-Linked-Etag" => "\"abc\"" }, ""])
    response = @client.head("http://127.0.0.1:#{server.port}/f")

    assert_equal 302, response.status
    assert_equal "\"abc\"", response.headers["x-linked-etag"]
    assert_equal(["/f"], server.requests.map { |r| r[:path] })
  end

  def test_get_streams_the_body_into_an_io_and_returns_a_response
    server = serve("/f" => [200, {}, "weights"])
    io = StringIO.new
    response = @client.get("http://127.0.0.1:#{server.port}/f", {}, io:)

    assert_equal 200, response.status
    assert_equal "weights", io.string
  end

  def test_get_without_an_io_returns_the_body
    server = serve("/api" => [200, {}, "{\"sha\":\"x\"}"])

    assert_equal "{\"sha\":\"x\"}", @client.get("http://127.0.0.1:#{server.port}/api").headers["body"]
  end

  def test_a_redirect_is_followed_and_the_token_stays_on_the_same_host
    target = serve("/real" => [200, {}, "bytes"])
    server = serve("/f" => [302, { "Location" => "http://127.0.0.1:#{target.port}/real" }, ""])
    io = StringIO.new
    @client.get("http://127.0.0.1:#{server.port}/f", { "Authorization" => "Bearer t" }, io:)

    assert_equal "bytes", io.string
    assert_equal "Bearer t", target.requests.first[:headers]["authorization"]
  end

  def test_the_token_does_not_follow_a_redirect_to_another_host
    target = serve("/real" => [200, {}, "bytes"])
    server = serve("/f" => [302, { "Location" => "http://localhost:#{target.port}/real" }, ""])
    @client.get("http://127.0.0.1:#{server.port}/f", { "Authorization" => "Bearer t" },
                io: StringIO.new)

    assert_nil target.requests.first[:headers]["authorization"], "a CDN is not sent the Hub's token"
  end

  def test_a_failure_is_a_status_and_a_loop_of_redirects_is_refused
    server = serve("/loop" => [302, { "Location" => "/loop" }, ""])

    assert_equal 404,
                 @client.get("http://127.0.0.1:#{server.port}/missing", {}, io: StringIO.new).status
    assert_raises(RPEFT::ModelLoadError) { @client.get("http://127.0.0.1:#{server.port}/loop") }
  end
end
